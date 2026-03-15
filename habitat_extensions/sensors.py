from copy import deepcopy
from typing import Any

import numpy as np
from gym import Space, spaces
from habitat.config import Config
from habitat.core.registry import registry
from habitat.core.simulator import Sensor, SensorTypes, Simulator
from habitat.sims.habitat_simulator.actions import HabitatSimActions
from habitat.tasks.nav.shortest_path_follower import ShortestPathFollower
from numpy import ndarray

from habitat_extensions.shortest_path_follower import (
    ShortestPathFollowerCompat,
)
from habitat_extensions.task import VLNExtendedEpisode


@registry.register_sensor(name="GlobalGPSSensor")
class GlobalGPSSensor(Sensor):
    """Current agent location in global coordinate frame"""

    cls_uuid: str = "globalgps"

    def __init__(
        self, *args: Any, sim: Simulator, config: Config, **kwargs: Any
    ):
        self._sim = sim
        self._dimensionality = config.DIMENSIONALITY
        super().__init__(config=config)

    def _get_uuid(self, *args: Any, **kwargs: Any):
        return self.cls_uuid

    def _get_sensor_type(self, *args: Any, **kwargs: Any):
        return SensorTypes.POSITION

    def _get_observation_space(self, *args: Any, **kwargs: Any):
        return spaces.Box(
            low=np.finfo(np.float).min,
            high=np.finfo(np.float).max,
            shape=(self._dimensionality,),
            dtype=np.float,
        )

    def get_observation(self, *args: Any, **kwargs: Any):
        agent_position = self._sim.get_agent_state().position
        if self._dimensionality == 2:
            agent_position = np.array([agent_position[0], agent_position[2]])
        return agent_position.astype(np.float32)


@registry.register_sensor
class VLNOracleProgressSensor(Sensor):
    """Relative progress towards goal"""

    cls_uuid: str = "progress"

    def __init__(
        self, sim: Simulator, config: Config, *args: Any, **kwargs: Any
    ) -> None:
        self._sim = sim
        super().__init__(config=config)

    def _get_uuid(self, *args: Any, **kwargs: Any) -> str:
        return self.cls_uuid

    def _get_sensor_type(self, *args: Any, **kwargs: Any) -> SensorTypes:
        return SensorTypes.MEASUREMENT

    def _get_observation_space(self, *args: Any, **kwargs: Any) -> Space:
        return spaces.Box(low=0.0, high=1.0, shape=(1,), dtype=np.float)

    def get_observation(self, *args: Any, episode, **kwargs: Any) -> float:
        import math # 记得在文件最上方或者这里导入 math
        
        # 1. 先计算出原版的直线进度 (0.0 到 1.0 之间)
        distance_to_target = self._sim.geodesic_distance(
            self._sim.get_agent_state().position.tolist(),
            episode.goals[0].position,
        )

        if not np.isfinite(distance_to_target):
            return np.array([0.0], dtype=np.float32)

        distance_from_start = episode.info["geodesic_distance"]
        linear_progress = (distance_from_start - distance_to_target) / distance_from_start
        linear_progress = max(0.0, min(1.0, float(linear_progress))) # 确保在 0~1 之间

        # ================= 🎓 你的核心创新点开始 =================
        # 2. 获取当前任务的地标数量
        landmarks = getattr(episode, "landmarks", [])
        valid_landmarks = [lm for lm in landmarks if lm and lm != 'none']
        num_landmarks = len(valid_landmarks)
        
        # 3. 混合打分逻辑
        if num_landmarks > 0:
            total_milestones = num_landmarks + 1 # 地标数量 + 最终终点
            
            # 计算当前属于第几个阶梯 (向下取整)
            # 例如 4 个地标，total_milestones=5。如果 linear_progress=0.45，0.45*5=2.25，处于第 2 阶梯
            current_tier = math.floor(linear_progress * total_milestones)
            
            # 确保即使进度达到 1.0，tier 也不会越界
            current_tier = min(current_tier, total_milestones)
            
            # 计算阶梯基础分
            staircase_progress = current_tier / total_milestones
            
            # 融合打分：70% 权重给阶梯突破，30% 权重给直线微调
            final_progress = 0.7 * staircase_progress + 0.3 * linear_progress
        else:
            # 如果这条数据刚好没提取出地标，退化为原版方案作为保底
            final_progress = linear_progress
        # ================= 🎓 你的核心创新点结束 =================

        return np.array([final_progress], dtype=np.float32)


@registry.register_sensor
class AngleFeaturesSensor(Sensor):
    """Returns a fixed array of features describing relative camera poses based
    on https://arxiv.org/abs/1806.02724. This encodes heading angles but
    assumes a single elevation angle.
    """

    cls_uuid: str = "angle_features"

    def __init__(self, *args: Any, config: Config, **kwargs: Any) -> None:
        self.cameras = config.CAMERA_NUM
        super().__init__(config)
        orient = [np.pi * 2 / self.cameras * i for i in range(self.cameras)]
        self.angle_features = np.stack(
            [np.array([np.sin(o), np.cos(o), 0.0, 1.0]) for o in orient]
        )

    def _get_uuid(self, *args: Any, **kwargs: Any) -> str:
        return self.cls_uuid

    def _get_sensor_type(self, *args: Any, **kwargs: Any) -> SensorTypes:
        return SensorTypes.HEADING

    def _get_observation_space(self, *args: Any, **kwargs: Any) -> Space:
        return spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(self.cameras, 4),
            dtype=np.float,
        )

    def get_observation(self, *args: Any, **kwargs: Any) -> ndarray:
        return deepcopy(self.angle_features)


@registry.register_sensor
class ShortestPathSensor(Sensor):
    """Provides the next action to follow the shortest path to the goal."""

    cls_uuid: str = "shortest_path_sensor"

    def __init__(
        self, *args: Any, sim: Simulator, config: Config, **kwargs: Any
    ):
        super().__init__(config=config)
        cls = ShortestPathFollower
        if config.USE_ORIGINAL_FOLLOWER:
            cls = ShortestPathFollowerCompat
        self.follower = cls(sim, config.GOAL_RADIUS, return_one_hot=False)

    def _get_uuid(self, *args: Any, **kwargs: Any):
        return self.cls_uuid

    def _get_sensor_type(self, *args: Any, **kwargs: Any):
        return SensorTypes.TACTILE

    def _get_observation_space(self, *args: Any, **kwargs: Any):
        return spaces.Box(low=0.0, high=100, shape=(1,), dtype=np.float)

    def get_observation(self, *args: Any, episode, **kwargs: Any):
        best_action = self.follower.get_next_action(episode.goals[0].position)
        if best_action is None:
            best_action = HabitatSimActions.STOP
        return np.array([best_action])


@registry.register_sensor
class RxRInstructionSensor(Sensor):
    """Loads pre-computed intruction features from disk in the baseline RxR
    BERT file format.
    https://github.com/google-research-datasets/RxR/tree/7a6b87ba07959f5176aa336192a8c5dc85ca1b8e#downloading-bert-text-features
    """

    cls_uuid: str = "rxr_instruction"

    def __init__(self, *args: Any, config: Config, **kwargs: Any):
        self.features_path = config.features_path
        super().__init__(config=config)

    def _get_uuid(self, *args: Any, **kwargs: Any) -> str:
        return self.cls_uuid

    def _get_sensor_type(self, *args: Any, **kwargs: Any):
        return SensorTypes.MEASUREMENT

    def _get_observation_space(self, *args: Any, **kwargs: Any):
        return spaces.Box(
            low=np.finfo(np.float).min,
            high=np.finfo(np.float).max,
            shape=(512, 768),
            dtype=np.float,
        )

    def get_observation(
        self, *args: Any, episode: VLNExtendedEpisode, **kwargs
    ):
        features = np.load(
            self.features_path.format(
                split=episode.instruction.split,
                id=int(episode.instruction.instruction_id),
                lang=episode.instruction.language.split("-")[0],
            )
        )
        feats = np.zeros((512, 768), dtype=np.float32)
        s = features["features"].shape
        feats[: s[0], : s[1]] = features["features"]
        return feats


@registry.register_sensor
class LandmarkSensor(Sensor):
    """提取出预处理好的里程碑地标文本，并将其转换为ASCII数字矩阵绕过PyTorch限制"""

    cls_uuid: str = "landmarks"

    def __init__(self, *args: Any, config: Config, **kwargs: Any) -> None:
        self.max_landmarks = getattr(config, "MAX_LANDMARKS", 20)
        self.max_length = 30  # 我们限制每个地标单词最长不超过30个字母
        super().__init__(config=config)

    def _get_uuid(self, *args: Any, **kwargs: Any) -> str:
        return self.cls_uuid

    def _get_sensor_type(self, *args: Any, **kwargs: Any) -> SensorTypes:
        return SensorTypes.MEASUREMENT

    def _get_observation_space(self, *args: Any, **kwargs: Any) -> Space:
        # ⚠️ 修改：告诉系统我们要传的是一个 (20, 30) 的纯整数矩阵
        return spaces.Box(
            low=0, 
            high=255, 
            shape=(self.max_landmarks, self.max_length), 
            dtype=np.int64
        )

    def get_observation(self, *args: Any, episode: Any, **kwargs: Any) -> Any:
        landmarks = getattr(episode, "landmarks", [])
        if not landmarks:
            landmarks = ["none"]
            
        # 建立一个全是 0 的矩阵
        res = np.zeros((self.max_landmarks, self.max_length), dtype=np.int64)
        
        # 将每个字母转换为 ASCII 码存入矩阵
        for i, word in enumerate(landmarks[:self.max_landmarks]):
            for j, char in enumerate(word[:self.max_length]):
                res[i, j] = ord(char) # ord() 会把 'a' 变成 97，这样 PyTorch 就认识了！
                
        return res