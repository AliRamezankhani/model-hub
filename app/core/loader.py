"""لود تنبل (lazy) مدل‌ها با کش LRU تا RAM پر نشود."""

from collections import OrderedDict
from threading import RLock

from app.config import settings
from app.core.registry import Registry
from app.runners import RUNNERS, BaseRunner


class ModelNotFound(Exception):
    pass


class UnsupportedFramework(Exception):
    pass


class ModelLoader:
    def __init__(self, registry: Registry, max_loaded: int):
        self.registry = registry
        self.max_loaded = max_loaded
        self._cache: OrderedDict[str, BaseRunner] = OrderedDict()
        self._lock = RLock()

    def get(self, model_id: str) -> BaseRunner:
        with self._lock:
            if model_id in self._cache:
                self._cache.move_to_end(model_id)
                return self._cache[model_id]

            found = self.registry.get_model(model_id)
            if found is None:
                raise ModelNotFound(model_id)
            manifest, folder = found

            runner_cls = RUNNERS.get(manifest.framework)
            if runner_cls is None:
                raise UnsupportedFramework(manifest.framework)

            runner = runner_cls(manifest, folder)
            runner.load()
            self._cache[model_id] = runner

            while len(self._cache) > self.max_loaded:
                _, old = self._cache.popitem(last=False)
                old.unload()
            return runner

    def loaded_ids(self) -> list[str]:
        with self._lock:
            return list(self._cache.keys())

    def clear(self) -> None:
        """بعد از reload یا train مجدد، کش را خالی می‌کند."""
        with self._lock:
            for r in self._cache.values():
                r.unload()
            self._cache.clear()


from app.core.registry import registry  # noqa: E402

loader = ModelLoader(registry, settings.max_loaded_models)
