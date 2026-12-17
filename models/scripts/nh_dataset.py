# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Hydro-Québec
"""NeuralHydrology dataset for reach-level discharge with ERA5 and SWOT inputs.

Expected layout of ``data_dir``:
    time_series/<basin_id>.nc            daily dynamic inputs and target, dimension ``date``
    attributes/static_attributes.csv     one row per basin, first column = basin id
"""

from pathlib import Path

import pandas as pd
import xarray as xr
from neuralhydrology.datasetzoo.basedataset import BaseDataset
from neuralhydrology.utils.config import Config


class SwotDischargeDataset(BaseDataset):
    """NeuralHydrology dataset that reads one NetCDF file per basin and a static attribute table."""

    # PLR0913: signature imposed by neuralhydrology BaseDataset.
    def __init__(  # noqa: PLR0913
        self,
        cfg: Config,
        is_train: bool,
        period: str,
        basin: str | None = None,
        additional_features: list[dict] | None = None,
        id_to_int: dict[str, int] | None = None,
        scaler: dict | None = None,
    ) -> None:
        super().__init__(
            cfg=cfg,
            is_train=is_train,
            period=period,
            basin=basin,
            additional_features=additional_features or [],
            id_to_int=id_to_int,
            scaler=scaler or {},
        )

    def _load_basin_data(self, basin: str) -> pd.DataFrame:
        path = Path(self.cfg.data_dir) / "time_series" / f"{basin}.nc"
        return xr.open_dataset(path).to_dataframe()

    def _load_attributes(self) -> pd.DataFrame:
        df = pd.read_csv(Path(self.cfg.data_dir) / "attributes" / "static_attributes.csv", dtype={0: str})
        return df.set_index(df.columns[0]).loc[self.basins]
