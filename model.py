#!/usr/bin/env python3

import logging
import os
import pickle
import time
from dataclasses import dataclass
from typing import Any, List, Optional

import redis
import redis_lock
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

from utils import ModelState, SplitData

logger = logging.getLogger(__name__)


@dataclass
class ActionConfig:
    """Args for actions to take in the Redis Queue"""

    run_eval: bool = False
    run_cv: bool = False
    run_full_train: bool = False


class ModelHandler:
    """Base class for model operations with Redis integration."""

    def __init__(
        self,
        redis_connection_string: str,
        model_state: ModelState,
        global_config: dict,
    ):
        self.state = model_state
        self.split_dir = global_config["split_dir"]
        self.model_cache_dir = global_config["model_caching"]["dir"]
        self.lock_timeout = global_config["lock_timeout"]

        host, port = redis_connection_string.strip().split(":")
        self.redis = redis.Redis(host=host, port=int(port), decode_responses=False)

        os.makedirs(self.model_cache_dir, exist_ok=True)
        self._initialize_redis_state()

    @classmethod
    def from_connection_file(
        cls,
        model_state: ModelState,
        connection_file: str = "redis_connection.txt",
        **kwargs,
    ) -> "ModelHandler":
        """Create Model instance from Redis connection file."""
        with open(connection_file, "r") as f:
            connection_string = f.read().strip()
        return cls(connection_string, model_state, **kwargs)

    @property
    def model_file(self):
        return f"{self.model_cache_dir}/{self.state.config_hash}.pkl"

    @property
    def state_key(self):
        return f"state:{self.state.config_hash}"

    @property
    def split_data_path(self):
        return f"{self.split_dir}/split_{self.state.split_id}.pkl"

    def _initialize_redis_state(self):
        """Initialize model config in Redis if it doesn't exist."""
        serialized_config = pickle.dumps(self.state)
        if self.redis.set(self.state_key, serialized_config, nx=True):
            logger.debug(f"Initialized Redis state for {self.state.config_hash}")

    def get_state(self) -> ModelState:
        """Get fresh state from Redis."""
        state_data = self.redis.get(self.state_key)
        if state_data:
            return pickle.loads(state_data)
        return self.state

    def save_state(self, state: ModelState):
        """Save model state to Redis."""
        serialized_state = pickle.dumps(state)
        self.redis.set(self.state_key, serialized_state)
        logger.debug(f"Saved state for {state.config_hash}")

    def load_fitted_model(self) -> Optional[Pipeline]:
        """Load fitted model from disk."""
        if not os.path.exists(self.model_file):
            return None
        try:
            with open(self.model_file, "rb") as f:
                model = pickle.load(f)
            logger.debug(f"Loaded fitted model from {self.model_file}")
            return model
        except Exception as e:
            logger.error(f"Failed to load fitted model: {e}")
            return None

    def delete_all_data(self):
        """Delete all data for this model from Redis and disk."""
        self.redis.delete(self.state_key)
        self.redis.srem("completed_models", self.state.config_hash)

        if os.path.exists(self.model_file):
            os.remove(self.model_file)

        logger.info(f"Deleted all data for {self.state.config_hash}")

    @staticmethod
    def get_queue_length(
        redis_connection_string: str, queue_name: str = "model_queue"
    ) -> int:
        """Get the current queue length."""
        host, port = redis_connection_string.strip().split(":")
        r = redis.Redis(host=host, port=int(port), decode_responses=False)
        return r.llen(queue_name)


class ModelManager(ModelHandler):
    def add_to_queue(
        self,
        action_config: ActionConfig,
        queue_name: str = "model_queue",
    ):
        """Add model configuration to Redis queue."""
        serialized_item = pickle.dumps((action_config, self.state))
        self.redis.lpush(queue_name, serialized_item)
        logger.info(f"Added model {self.state.config_hash} to queue {queue_name}")


class ModelWorker(ModelHandler):
    def __init__(self, action_config: ActionConfig, **kwargs):
        self.action_config = action_config
        super().__init__(**kwargs)

    def get_split_data(self) -> SplitData:
        """Load split data from disk."""
        with open(self.split_data_path, "rb") as f:
            return pickle.load(f)

    def run(self):
        """Execute the configured actions with individual lock/update cycles."""
        if self.action_config.run_eval:
            self._run_evaluation()
        if self.action_config.run_cv:
            self._run_cross_validation()
        if self.action_config.run_full_train:
            self._run_full_train()

    def _safe_update_field(self, field_name: str, value: Any):
        """Update a field in Redis state with lock protection."""
        if field_name == "model":
            self._save_fitted_model_with_model(value)
            return

        lock_key = f"model_lock:{self.state.config_hash}"
        lock = redis_lock.Lock(self.redis, lock_key, timeout=self.lock_timeout)

        if not lock.acquire(blocking=True, timeout=30):
            raise RuntimeError(f"Could not acquire lock for {self.state.config_hash}")

        try:
            config_data = self.redis.get(self.state_key)
            if not config_data:
                raise RuntimeError(
                    f"No config found in Redis for {self.state.config_hash}"
                )

            fresh_config = pickle.loads(config_data)
            setattr(fresh_config, field_name, value)
            serialized_config = pickle.dumps(fresh_config)
            self.redis.set(self.state_key, serialized_config)
            logger.debug(f"Updated {field_name} for {self.state.config_hash}")
        finally:
            lock.release()

    def _run_evaluation(self):
        """Run evaluation and update validation score."""
        val_score = self._perform_evaluation()
        self._safe_update_field("validate_score", val_score)

    def _run_cross_validation(self):
        """Run cross-validation and update CV scores."""
        split_data = self.get_split_data()
        cv_scores = self._perform_cross_validation(split_data)
        if cv_scores:
            self._safe_update_field("cv_scores", cv_scores)

    def _run_full_train(self):
        """Run full training and save model to disk."""
        split_data = self.get_split_data()
        model = self._perform_full_train(split_data)
        if model is not None:
            self._save_fitted_model_with_model(model)

    def _perform_evaluation(self) -> float:
        """Fit the model and evaluate it."""
        start_time = time.time()
        split_data = self.get_split_data()
        logger.info(f"Starting evaluation for {self.state.config_hash}")

        if split_data.X_train is None or split_data.X_val is None:
            raise ValueError("No train/validation data available")

        pipe = self.state.get_empty_pipe()
        pipe.fit(split_data.X_train.copy(), split_data.y_train.copy())
        pred_proba = pipe.predict_proba(split_data.X_val)[:, 1]
        score = float(roc_auc_score(split_data.y_val, pred_proba))

        elapsed = time.time() - start_time
        logger.info(f"Completed evaluation in {elapsed:.2f}s with score {score:.4f}")
        return score

    def _perform_cross_validation(self, split_data: SplitData) -> List[float]:
        """Perform cross-validation and return scores."""
        if (
            not split_data.cv_indices
            or split_data.X_cv is None
            or split_data.y_cv is None
        ):
            raise ValueError("CV data not available")

        cv_scores = []
        for i, (train_idx, val_idx) in enumerate(split_data.cv_indices):
            logger.info(f"Training CV fold {i + 1}/{len(split_data.cv_indices)}")

            X_train_fold = split_data.X_cv.loc[train_idx].copy()
            y_train_fold = split_data.y_cv.loc[train_idx].copy()
            X_val_fold = split_data.X_cv.loc[val_idx]
            y_val_fold = split_data.y_cv.loc[val_idx]

            pipeline = self.state.get_empty_pipe()
            pipeline.fit(X_train_fold, y_train_fold)
            y_pred_proba = pipeline.predict_proba(X_val_fold)[:, 1]
            score = roc_auc_score(y_val_fold, y_pred_proba)
            cv_scores.append(float(score))

        mean_score = sum(cv_scores) / len(cv_scores)
        logger.info(f"CV completed with mean score: {mean_score:.4f}")
        return cv_scores

    def _perform_full_train(self, split_data: SplitData) -> Pipeline:
        """Perform full training and return fitted model."""
        logger.info(f"Performing full training for {self.state.pipeline_name}")

        pipeline = self.state.get_empty_pipe()
        pipeline.fit(split_data.X_train, split_data.y_train)

        logger.info("Full training completed")
        return pipeline

    def _save_fitted_model_with_model(self, model: Pipeline):
        """Save fitted model to disk."""
        with open(self.model_file, "wb") as f:
            pickle.dump(model, f)
        logger.info(f"Saved fitted model to {self.model_file}")

    @staticmethod
    def pop_from_queue(
        redis_connection_string: str,
        queue_name: str,
        global_config,
    ) -> Optional["ModelWorker"]:
        """Pop a model from the queue and return ModelWorker instance."""
        host, port = redis_connection_string.strip().split(":")
        r = redis.Redis(host=host, port=int(port), decode_responses=False)

        serialized_config = r.rpop(queue_name)
        if serialized_config is None:
            return None

        action_config, model_state = pickle.loads(serialized_config)
        return ModelWorker(
            action_config,
            redis_connection_string=redis_connection_string,
            model_state=model_state,
            global_config=global_config,
        )
