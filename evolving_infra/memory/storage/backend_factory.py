# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to SGLang project
"""Storage backend factory for EvolvingInfra (Mooncake Shared L2 + file/dynamic)."""

import importlib
import logging
from typing import Any, Dict

from decoupled_engine.srt.mem_cache.hicache_storage import (
    HiCacheStorage,
    HiCacheStorageConfig,
    _maybe_wrap_hicache_storage_failure_injector,
)

logger = logging.getLogger(__name__)


class StorageBackendFactory:
    """Factory for creating storage backend instances with lazy loading."""

    _registry: Dict[str, Dict[str, Any]] = {}

    @staticmethod
    def _load_backend_class(
        module_path: str, class_name: str, backend_name: str
    ) -> type[HiCacheStorage]:
        try:
            module = importlib.import_module(module_path)
            backend_class = getattr(module, class_name)
            if not issubclass(backend_class, HiCacheStorage):
                raise TypeError(
                    f"Backend class {class_name} must inherit from HiCacheStorage"
                )
            return backend_class
        except ImportError as e:
            raise ImportError(
                f"Failed to import backend '{backend_name}' from '{module_path}': {e}"
            ) from e
        except AttributeError as e:
            raise AttributeError(
                f"Class '{class_name}' not found in module '{module_path}': {e}"
            ) from e

    @classmethod
    def register_backend(cls, name: str, module_path: str, class_name: str) -> None:
        if name in cls._registry:
            logger.warning(f"Backend '{name}' is already registered, overwriting")

        def loader() -> type[HiCacheStorage]:
            return cls._load_backend_class(module_path, class_name, name)

        cls._registry[name] = {
            "loader": loader,
            "module_path": module_path,
            "class_name": class_name,
        }

    @classmethod
    def create_backend(
        cls,
        backend_name: str,
        storage_config: HiCacheStorageConfig,
        mem_pool_host: Any,
        **kwargs,
    ) -> HiCacheStorage:
        backend = StorageBackendFactory._do_create_backend(
            backend_name,
            storage_config,
            mem_pool_host,
            **kwargs,
        )
        return _maybe_wrap_hicache_storage_failure_injector(backend)

    @classmethod
    def _do_create_backend(
        cls,
        backend_name: str,
        storage_config: HiCacheStorageConfig,
        mem_pool_host: Any,
        **kwargs,
    ) -> HiCacheStorage:
        if backend_name in cls._registry:
            registry_entry = cls._registry[backend_name]
            backend_class = registry_entry["loader"]()
            logger.info(
                f"Creating storage backend '{backend_name}' "
                f"({registry_entry['module_path']}.{registry_entry['class_name']})"
            )
            return cls._create_builtin_backend(
                backend_name, backend_class, storage_config, mem_pool_host
            )

        if backend_name == "dynamic" and storage_config.extra_config is not None:
            return cls._create_dynamic_backend(
                storage_config.extra_config, storage_config, mem_pool_host, **kwargs
            )

        available_backends = list(cls._registry.keys())
        raise ValueError(
            f"Unknown storage backend '{backend_name}'. "
            f"Registered backends: {available_backends}."
        )

    @classmethod
    def _create_dynamic_backend(
        cls,
        backend_config: Dict[str, Any],
        storage_config: HiCacheStorageConfig,
        mem_pool_host: Any,
        **kwargs,
    ) -> HiCacheStorage:
        for field in ("backend_name", "module_path", "class_name"):
            if field not in backend_config:
                raise ValueError(
                    f"Missing required field '{field}' in backend config for 'dynamic' backend"
                )
        backend_name = backend_config["backend_name"]
        module_path = backend_config["module_path"]
        class_name = backend_config["class_name"]
        backend_class = cls._load_backend_class(module_path, class_name, backend_name)
        return backend_class(storage_config, kwargs)

    @classmethod
    def _create_builtin_backend(
        cls,
        backend_name: str,
        backend_class: type[HiCacheStorage],
        storage_config: HiCacheStorageConfig,
        mem_pool_host: Any,
    ) -> HiCacheStorage:
        if backend_name == "file":
            return backend_class(storage_config)
        if backend_name == "mooncake":
            return backend_class(storage_config, mem_pool_host)
        raise ValueError(f"Unknown built-in backend: {backend_name}")


StorageBackendFactory.register_backend(
    "file", "decoupled_engine.srt.mem_cache.hicache_storage", "HiCacheFile"
)
StorageBackendFactory.register_backend(
    "mooncake",
    "decoupled_engine.srt.mem_cache.storage.mooncake_store.mooncake_store",
    "MooncakeStore",
)
