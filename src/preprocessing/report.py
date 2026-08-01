from pathlib import Path
import cv2
import numpy as np
import json



def analyze_image_folder(folder_path: Path):

    image_files = list(folder_path.glob("*.png"))

    if len(image_files) == 0:
        return {
            "number_of_images": 0
        }


    shapes = []
    dtypes = []

    means = []
    stds = []


    for image_path in image_files:

        image = cv2.imread(
            str(image_path)
        )

        if image is None:
            continue


        shapes.append(
            list(image.shape)
        )

        dtypes.append(
            str(image.dtype)
        )


        means.append(
            float(np.mean(image))
        )

        stds.append(
            float(np.std(image))
        )


    return {

        "number_of_images": len(image_files),

        "image_shape_examples": shapes[:5],

        "data_types": list(set(dtypes)),

        "mean_pixel_value": float(
            np.mean(means)
        ),

        "pixel_standard_deviation": float(
            np.mean(stds)
        )
    }



def analyze_normalized_folder(folder_path: Path):

    files = list(
        folder_path.glob("*.npy")
    )


    if len(files) == 0:

        return {
            "number_of_files": 0
        }


    sample = np.load(
        str(files[0])
    )


    return {

        "number_of_files": len(files),

        "array_shape": list(
            sample.shape
        ),

        "data_type": str(
            sample.dtype
        ),

        "example_mean": float(
            np.mean(sample)
        ),

        "example_std": float(
            np.std(sample)
        )

    }



def generate_preprocessing_report(
    project_root: Path
):

    exp_path = (
        project_root
        / "outputs"
        / "EXP03"
    )


    report = {


        "Border Crop":
        analyze_image_folder(
            exp_path / "border_crop"
        ),


        "Ben Graham":
        analyze_image_folder(
            exp_path / "ben_graham"
        ),


        "CLAHE":
        analyze_image_folder(
            exp_path / "clahe"
        ),


        "Resize":
        analyze_image_folder(
            exp_path / "resize"
        ),


        "ImageNet Normalization":
        analyze_normalized_folder(
            exp_path / "normalize"
        )

    }


    report_path = (
        exp_path
        / "preprocessing_report.json"
    )


    with open(
        report_path,
        "w"
    ) as f:

        json.dump(
            report,
            f,
            indent=4
        )


    print(
        "\nPreprocessing report generated:"
    )

    print(
        report_path
    )



__all__ = [
    "generate_preprocessing_report"
]