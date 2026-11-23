from src.data.imagenet_meta import (
    load_ilsvrc_id_to_wnid,
    load_val_ground_truth,
    load_val_wnids_from_kaggle_csv,
    val_image_name,
)


def test_val_image_name_formatting():
    assert val_image_name(1) == "ILSVRC2012_val_00000001.JPEG"
    assert val_image_name(50000) == "ILSVRC2012_val_00050000.JPEG"


def test_load_val_ground_truth(tmp_path):
    path = tmp_path / "ground_truth.txt"
    path.write_text("5\n12\n999\n")
    assert load_val_ground_truth(path) == [5, 12, 999]


def test_load_ilsvrc_id_to_wnid_from_csv(tmp_path):
    path = tmp_path / "meta.csv"
    path.write_text("ilsvrc_id,wnid\n1,n01530575\n2,n01695060\n")
    mapping = load_ilsvrc_id_to_wnid(path)
    assert mapping == {1: "n01530575", 2: "n01695060"}


def test_load_val_wnids_from_kaggle_csv(tmp_path):
    path = tmp_path / "LOC_val_solution.csv"
    path.write_text(
        "ImageId,PredictionString\n"
        "ILSVRC2012_val_00000001,n01751748 36 54 269 346\n"
        "ILSVRC2012_val_00000002,n09246464 1 1 362 497\n"
    )
    mapping = load_val_wnids_from_kaggle_csv(path)
    assert mapping == {
        "ILSVRC2012_val_00000001.JPEG": "n01751748",
        "ILSVRC2012_val_00000002.JPEG": "n09246464",
    }
