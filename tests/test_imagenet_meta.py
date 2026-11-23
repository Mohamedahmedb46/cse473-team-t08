from src.data.imagenet_meta import load_ilsvrc_id_to_wnid, load_val_ground_truth, val_image_name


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
