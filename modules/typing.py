from pathlib import Path
from typing import Protocol, Self
from numpy.typing import NDArray
import numpy as np



class SequenceModel(Protocol):
    def fit(
        self,
        xs_train: list[NDArray[np.float32]],
        ys_train: list[NDArray[np.int64]],
    ) -> "SequenceModel": ...

    def predict_chances(
        self,
        xs_valid: list[NDArray[np.float32]],
    ) -> list[NDArray[np.float32]]: ...

    def get_meta_data(self) -> dict[str, object]: ...


class SaveableModel(SequenceModel):
    def save(self, path: str | Path) -> tuple[Self, Path]: ...
    def load(self, path: str | Path) -> Self: ...

class BaseModel(SaveableModel):
    pass