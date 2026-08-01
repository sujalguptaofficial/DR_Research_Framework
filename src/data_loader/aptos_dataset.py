from pathlib import Path

import numpy as np
import pandas as pd

import torch
from torch.utils.data import Dataset


class APTOSDataset(Dataset):
    """
    PyTorch Dataset for normalized APTOS retinal images.

    Input:
        EXP03 normalized .npy files

    Output:
        image tensor + DR label
    """


    def __init__(
        self,
        csv_file: Path,
        image_dir: Path,
    ):

        self.data = pd.read_csv(csv_file)

        self.image_dir = Path(image_dir)


        required_columns = [
            "id_code",
            "diagnosis",
        ]


        for column in required_columns:

            if column not in self.data.columns:

                raise ValueError(
                    f"Missing column: {column}"
                )


        print(
            f"Dataset loaded: {len(self.data)} images"
        )



    def __len__(self):

        return len(self.data)



    def __getitem__(self, index):

        row = self.data.iloc[index]


        image_id = row["id_code"]

        label = row["diagnosis"]



        image_path = (
            self.image_dir /
            f"{image_id}.npy"
        )


        if not image_path.exists():

            raise FileNotFoundError(
                f"Missing image: {image_path}"
            )


        image = np.load(
            image_path
        )


        # numpy:
        # H x W x C
        #
        # PyTorch:
        # C x H x W

        image = torch.tensor(
            image,
            dtype=torch.float32
        )


        image = image.permute(
            2,
            0,
            1
        )


        label = torch.tensor(
            label,
            dtype=torch.long
        )


        return image, label