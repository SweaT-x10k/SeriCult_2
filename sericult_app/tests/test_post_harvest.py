from io import BytesIO
from pathlib import Path
import sys
from zipfile import ZipFile

from PIL import Image, ImageDraw
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import notebook_runtime as ML


def test_renditta_and_raw_silk_targets():
    assert ML.renditta(20, 3) == pytest.approx(20 / 3)
    assert ML.renditta(20, 0) is None
    with pytest.raises(ValueError):
        ML.renditta(20, 21)
    header = ",".join(ML.REELING_COLUMNS)
    lots = ML.read_lots(BytesIO(f"{header}\nlot,group,2,20,800,20,4,3,80,100\n".encode()))
    assert lots.loc[0, ML.REELING_TARGETS].tolist() == [80., 75.]


def test_reeling_demo_trains_and_returns_two_targets():
    lots = ML.read_lots(BytesIO(ML.reeling_demo()))
    model, metrics = ML.fit_reeling(lots)
    assert len(lots) == 48 and lots["reeler_id"].nunique() == 4
    assert len(metrics) == 2
    assert metrics["Model MAE (pp)"].between(0, 100).all()
    assert model.predict(lots[ML.REELING_FEATURES].head()).shape == (5, 2)


def _fixture_photo(color, offset):
    image = Image.new("RGB", (96, 96), "black")
    ImageDraw.Draw(image).ellipse((25 + offset, 18, 65 + offset, 78), fill=color)
    photo = BytesIO()
    image.save(photo, format="PNG")
    return photo.getvalue()


def test_photo_grader_trains_with_batch_holdouts():
    training = BytesIO()
    with ZipFile(training, "w") as archive:
        for batch in range(3):
            for label, rgb in [("clean", (240, 235, 211)), ("stained", (150, 60, 35))]:
                archive.writestr(f"{label}/b{batch}/photo.png", _fixture_photo(rgb, batch))
    model, score, matrix, count, batches = ML.fit_photo_grader(training)
    assert (count, batches) == (6, 3)
    assert matrix.to_numpy().sum() == count
    assert score >= .5
    assert model.predict([ML.photo_features(_fixture_photo((235, 232, 214), 3))])[0] == "clean"


def test_photo_grader_rejects_duplicate_data_across_batches():
    training = BytesIO()
    photo = _fixture_photo((230, 200, 170), 0)
    with ZipFile(training, "w") as archive:
        archive.writestr("clean/a/photo.png", photo)
        archive.writestr("clean/b/photo.png", photo)
    with pytest.raises(ValueError, match="duplicate photo"):
        ML.fit_photo_grader(training)
