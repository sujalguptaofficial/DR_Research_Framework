from pathlib import Path

from src.dataset_intelligence.visualization import class_distribution_plot
from src.dataset_intelligence.pie_chart import class_distribution_pie
from src.dataset_intelligence.sample_images import sample_images
from src.dataset_intelligence.dataset_profile import dataset_profile
from src.dataset_intelligence.image_quality import image_quality
from src.dataset_intelligence.class_distribution import class_distribution
from src.dataset_intelligence.image_statistics import image_statistics


def run_analysis(project_root: Path):

    dataset_path = project_root / "dataset"

    print("\n" + "=" * 60)
    print("DATASET INTELLIGENCE")
    print("=" * 60)

    dataset_profile(dataset_path)

    class_distribution(dataset_path)
    image_statistics(dataset_path)
    output_dir = project_root / "outputs" / "EXP02"
    class_distribution_plot(dataset_path, output_dir)
    class_distribution_pie(dataset_path, output_dir)
    sample_images(dataset_path, output_dir)
    image_quality(dataset_path)