import numpy as np
import pytest

from rockdetector.training import labelled_patches, parse_label_csv


def test_labelled_patches_keeps_rock_and_not_only() -> None:
    ids = np.array(["A:1:2", "A:3:4", "B:5:6"])
    patches = np.arange(3 * 121).reshape(3, 121)
    labels = {"A_1_2": "rock", "A_3_4": "unsure", "B_5_6": "not"}
    x, y = labelled_patches(ids, patches, labels)
    assert x.shape == (2, 121)
    assert y.tolist() == [1, 0]
    assert (x[0] == patches[0]).all() and (x[1] == patches[2]).all()


def test_labelled_patches_ignores_unknown_ids_and_empty() -> None:
    ids = np.array(["A:1:2"])
    x, y = labelled_patches(ids, np.zeros((1, 121)), {"Z_9_9": "rock"})
    assert x.shape == (0, 121) and y.shape == (0,)


def test_parse_label_csv(tmp_path) -> None:
    p = tmp_path / "l.csv"
    p.write_text("scene,row,col,label\nA,1,2,rock\nB,5,6,not\n")
    assert parse_label_csv(p) == {"A_1_2": "rock", "B_5_6": "not"}


def test_parse_label_csv_rejects_bad_label(tmp_path) -> None:
    p = tmp_path / "l.csv"
    p.write_text("scene,row,col,label\nA,1,2,boulder\n")
    with pytest.raises(ValueError):
        parse_label_csv(p)


def test_cli_train_adds_hand_labels(tmp_path, toy_patches) -> None:
    from rockdetector.cli import main

    x, y = toy_patches
    train = tmp_path / "train.csv"
    import pandas as pd

    df = pd.DataFrame(x.reshape(len(x), -1))
    df["label"] = y
    df.to_csv(train, index=False)
    np.savez_compressed(tmp_path / "c.npz", ids=np.array(["S:1:1", "S:2:2"]), patches=x[:2].reshape(2, -1))
    (tmp_path / "l.csv").write_text("scene,row,col,label\nS,1,1,rock\nS,2,2,not\n")
    model = tmp_path / "m.joblib"
    main(
        [
            "train",
            "--train",
            str(train),
            "--model",
            str(model),
            "--labels",
            str(tmp_path / "l.csv"),
            "--candidates",
            str(tmp_path / "c.npz"),
        ]
    )
    assert model.exists()
