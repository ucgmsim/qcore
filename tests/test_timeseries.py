"Tests for the qcore.timeseries module"

import shutil
import struct
import tempfile
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from qcore import timeseries


def make_seis_file(
    endianness: Literal["<", ">"],
    header: timeseries.LFSeisHeader,
    stations: pd.DataFrame,
    waveform: np.ndarray,
) -> bytearray:
    """Create an in-memory seis file from raw data.



    Parameters
    ----------
    header : timeseries.LFSeisHeader
        header parameters.
    stations : pd.DataFrame
        Station data
    waveform : np.ndarray
        Waveform array with shape (3, nt, nstat).

    Returns
    -------
    bytearray
        A bytearray contained the serialised seis file.
    """
    array = bytearray()
    byteorder = "little" if endianness == "<" else "big"
    array.extend(header.nstat.to_bytes(length=4, byteorder=byteorder))
    stations = stations.copy()
    stations["index"] = np.arange(len(stations))
    stations["nt"] = header.nt
    stations["dt"] = header.dt
    stations["rotation"] = header.rotation
    stations["resolution"] = header.resolution
    i4 = f"{endianness}i4"
    f4 = f"{endianness}f4"
    station_array = stations[
        [
            "index",
            "x",
            "y",
            "z",
            "nt",
            "dt",
            "resolution",
            "rotation",
            "lat",
            "lon",
            "station",
        ]
    ].to_records(
        index=False,
        column_dtypes={
            "index": i4,
            "x": i4,
            "y": i4,
            "z": i4,
            "nt": i4,
            "dt": f4,
            "resolution": f4,
            "rotation": f4,
            "lat": f4,
            "lon": f4,
            "station": "|S8",
        },
    )

    array.extend(station_array.tobytes())
    array.extend(waveform.tobytes())
    return array


def header_strategy(
    nstat: int | None, nt: int | None
) -> st.SearchStrategy[timeseries.LFSeisHeader]:
    """Construct a strategy for generating a valid LFSeis header file.

    Parameters
    ----------
    nstat : int | None
        If provided, fix the number of stations in the file.
    nt : int | None
        If provided, fix the number of timesteps in the file.

    Returns
    -------
    SearchStrategy
        A search strategy returning valid LFSeis file headers.
    """
    return st.builds(
        timeseries.LFSeisHeader,
        nstat=st.integers(min_value=1, max_value=10)
        if nstat is None
        else st.just(nstat),
        nt=st.integers(min_value=1, max_value=100) if nt is None else st.just(nt),
        dt=st.floats(
            min_value=2**-8,
            max_value=2**-5,
            allow_nan=False,
            allow_infinity=False,
            width=32,
        ),
        rotation=st.floats(
            min_value=-180.0,
            max_value=180.0,
            allow_nan=False,
            allow_infinity=False,
            width=32,
        ),
        resolution=st.floats(
            min_value=2**-4,
            max_value=100.0,
            allow_nan=False,
            allow_infinity=False,
            width=32,
        ),
    )


@st.composite
def seis_file_data(
    draw: st.DrawFn,
    nstat: int | None = None,
    nt: int | None = None,
) -> tuple[Literal["<"], timeseries.LFSeisHeader, pd.DataFrame, np.ndarray]:
    """A Hypothesis composite strategy to generate a tuple of valid arguments for the `make_seis_file` function.

    Parameters
    ----------
    draw : DrawFn
        The draw function.
    nstat : int | None
        If set, fix the number of stations in the file.
    nt : int | None
        If set fix the number of timesteps in the file.

    Returns
    -------
    byteorder : '<'
        The byteorder of the output file. Only machine byteorder for now.
    header : LFSeisHeader
        The header data.
    stations : DataFrame
        The stations dataframe.
    waveform : array of floats
        The synthetic waveform array.
    """

    # NOTE: Not easy to test with big endianess on a little endian machine due to limitations from numpy
    endianness = "<"

    header = draw(header_strategy(nstat, nt))

    nt = header.nt
    nstat = header.nstat

    stations_data = draw(
        st.lists(
            st.fixed_dictionaries(
                {
                    "x": st.integers(min_value=-1000, max_value=1000),
                    "y": st.integers(min_value=-1000, max_value=1000),
                    "z": st.integers(min_value=-1000, max_value=1000),
                    "lat": st.floats(
                        min_value=-90,
                        max_value=90,
                        allow_nan=False,
                        allow_infinity=False,
                        width=32,
                    ),
                    "lon": st.floats(
                        min_value=-180,
                        max_value=180,
                        allow_nan=False,
                        allow_infinity=False,
                        width=32,
                    ),
                    "station": st.text(
                        min_size=0,
                        max_size=8,
                        alphabet=st.characters(
                            codec="ascii",
                            blacklist_categories=("Cs",),
                        ),
                    ),
                }
            ),
            min_size=nstat,
            max_size=nstat,
        )
    )

    stations = pd.DataFrame(stations_data)
    stations["x"] = stations["x"].astype(np.int32)
    stations["y"] = stations["y"].astype(np.int32)
    stations["z"] = stations["z"].astype(np.int32)
    stations["lat"] = stations["lat"].astype(np.float32)
    stations["lon"] = stations["lon"].astype(np.float32)

    dtype = f"{endianness}f4"
    waveform = draw(
        arrays(
            dtype=dtype,
            shape=st.just((nt, nstat, timeseries._N_COMP)),
            elements=st.floats(allow_nan=False, width=32, allow_infinity=False),
        )
    )

    return (endianness, header, stations, waveform)


@pytest.fixture(scope="module")
def basic_lfseis_fp() -> Path:
    """Return the path to the real-world seis file test.

    Returns
    -------
    Path
        A path to R01_seis-00041.e3d.
    """
    return Path(__file__).parent / "R01_seis-00041.e3d"


def test_lf_seis_real_dtypes(basic_lfseis_fp: Path) -> None:
    """Test the LFSeis dtype inference on a real file."""
    with open(basic_lfseis_fp, "rb") as f:
        parser = timeseries.LFSeisParser(f)
        assert parser.i4 == "<i4"
        assert parser.f4 == "<f4"


def test_lf_seis_real_header(basic_lfseis_fp: Path) -> None:
    """Test header extraction for a real LFSeis file."""
    with open(basic_lfseis_fp, "rb") as f:
        parser = timeseries.LFSeisParser(f)
        header = parser.read_header()
        assert header.nstat == 12
        assert header.nt == 64000
        assert header.dt == pytest.approx(0.005)
        assert header.resolution == pytest.approx(0.1)
        assert header.rotation == pytest.approx(41.9)


def test_lf_seis_real_stations(basic_lfseis_fp: Path) -> None:
    """Test station extraction for a real LFSeis file."""
    with open(basic_lfseis_fp, "rb") as f:
        parser = timeseries.LFSeisParser(f)
        header = parser.read_header()
        stations = parser.read_stations(header.nstat)
        expected_df = pd.DataFrame(
            {
                "x": [
                    3067,
                    3089,
                    3068,
                    2984,
                    3041,
                    3094,
                    3037,
                    3097,
                    3085,
                    3113,
                    3110,
                    3082,
                ],
                "y": [
                    1114,
                    1147,
                    1138,
                    1162,
                    1167,
                    1169,
                    1164,
                    1165,
                    1150,
                    1152,
                    1181,
                    1178,
                ],
                "lat": [
                    -37.561370849609375,
                    -37.59678649902344,
                    -37.5784912109375,
                    -37.546661376953125,
                    -37.58294677734375,
                    -37.61482238769531,
                    -37.57856750488281,
                    -37.61378479003906,
                    -37.59654235839844,
                    -37.61402893066406,
                    -37.63230895996094,
                    -37.61412048339844,
                ],
                "lon": [
                    178.30628967285156,
                    178.30142211914062,
                    178.28973388671875,
                    178.19940185546875,
                    178.24520874023438,
                    178.28976440429688,
                    178.24392700195312,
                    178.2952880859375,
                    178.29576110839844,
                    178.31863403320312,
                    178.29493713378906,
                    178.27279663085938,
                ],
                "station": [
                    "MXZ",
                    "HBZ",
                    "0201050",
                    "12018d3",
                    "12018d4",
                    "12018f5",
                    "12018f6",
                    "12018f7",
                    "2201324",
                    "2201325",
                    "2201326",
                    "2201327",
                ],
            }
        )
        expected_df["x"] = expected_df["x"].astype(np.int32)
        expected_df["y"] = expected_df["y"].astype(np.int32)
        expected_df["lat"] = expected_df["lat"].astype(np.float32)
        expected_df["lon"] = expected_df["lon"].astype(np.float32)
        pd.testing.assert_frame_equal(stations, expected_df)


def test_lf_seis_real_waveforms(basic_lfseis_fp: Path) -> None:
    """Test waveform extraction for a basic LFSeis file."""
    with open(basic_lfseis_fp, "rb") as f:
        parser = timeseries.LFSeisParser(f)
        header = parser.read_header()
        _ = parser.read_stations(header.nstat)
        waveform = parser.read_waveform((header.nt, header.nstat, timeseries._N_COMP))
        assert waveform.dtype == np.float32
        assert waveform.max() == pytest.approx(83.34158)
        assert waveform.min() == pytest.approx(-61.9567)
        assert waveform.mean() == pytest.approx(0.057460602)
        assert waveform.std() == pytest.approx(4.2015386)


@given(inputs=seis_file_data())
def test_lf_seis_random(inputs: tuple) -> None:
    """Test that LFSeis parsing correctly extracts header, stations and waveforms."""
    endianness, header, stations, waveform = inputs
    seis_file_bytes = make_seis_file(*inputs)
    with tempfile.TemporaryFile() as f:
        f.write(seis_file_bytes)
        f.seek(0)
        parser = timeseries.LFSeisParser(f)
        assert parser.i4 == f"{endianness}i4"
        assert parser.f4 == f"{endianness}f4"
        read_header = parser.read_header()
        read_stations = parser.read_stations(read_header.nstat)
        read_waveform = parser.read_waveform(
            (header.nt, header.nstat, timeseries._N_COMP)
        )

    assert read_header.nstat == header.nstat
    assert read_header.nt == header.nt
    assert read_header.dt == pytest.approx(header.dt)
    assert read_header.resolution == pytest.approx(header.resolution)
    assert read_header.rotation == pytest.approx(header.rotation)
    read_stations["x"] = read_stations["x"].astype(np.int32)
    read_stations["y"] = read_stations["y"].astype(np.int32)
    read_stations["lat"] = read_stations["lat"].astype(np.float32)
    read_stations["lon"] = read_stations["lon"].astype(np.float32)
    stations["station"] = stations["station"].str.strip("\x00")
    pd.testing.assert_frame_equal(
        stations[["x", "y", "lat", "lon", "station"]], read_stations
    )
    assert read_waveform == pytest.approx(waveform)


@given(inputs=seis_file_data())
@settings(suppress_health_check=[HealthCheck.function_scoped_fixture])
def test_read_lf_seis_file(inputs: tuple, tmp_path: Path) -> None:
    """Test that _read_lfseis_file correctly reads an lfseis file from disk."""
    _, _, stations, waveform = inputs

    seis_file_bytes = make_seis_file(*inputs)
    seis_file_path = tmp_path / "seis_file"
    with open(seis_file_path, "wb") as f:
        f.write(seis_file_bytes)
    stations["station"] = stations["station"].str.strip("\x00")
    dset = timeseries._read_lfseis_file(seis_file_path)
    real_stations_mask = (stations["station"] != "").to_numpy()
    waveform = np.transpose(waveform[:, real_stations_mask, :3], (2, 1, 0))
    stations = stations.loc[real_stations_mask]

    for column in ["x", "y", "lat", "lon", "station"]:
        np.testing.assert_array_equal(dset[column].values, stations[column].values)

    assert dset.waveform.dims == ("component", "station", "time")
    np.testing.assert_array_equal(dset["waveform"].values, waveform)


def test_waveform_postprocessing_basic() -> None:
    """Test waveform processing correctly handles unitary case."""
    nstat = 10
    nt = 100
    waveform = np.ones(shape=(3, nstat, nt), dtype=np.float32)
    rotated_diffed_waveform = timeseries._postprocess_waveform(waveform, 0.0, 1.0)
    assert rotated_diffed_waveform.dtype == np.float32
    assert rotated_diffed_waveform == pytest.approx(np.zeros_like(waveform))


def test_waveform_postprocessing_reflection() -> None:
    """Test waveform processing correctly reflects y and z axes."""
    nstat = 10
    nt = 100

    waveform = np.ones(shape=(3, nstat, nt), dtype=np.float32)
    waveform *= np.arange(nt)

    rotated_diffed_waveform = timeseries._postprocess_waveform(waveform, 0.0, 1.0)
    expected_waveform = np.ones_like(waveform)
    # Y and Z are both reflected
    expected_waveform[1] *= -1
    expected_waveform[2] *= -1
    assert rotated_diffed_waveform == pytest.approx(expected_waveform)


def test_waveform_postprocessing_rotation_45() -> None:
    """Test waveform processing handles rotation correctly."""
    nstat = 1
    nt = 100
    dt = 1.0

    waveform = np.zeros(shape=(3, nstat, nt), dtype=np.float32)
    x_signal = np.arange(nt)
    waveform[0, :, :] = x_signal

    # Expected rotation (before differentiation)
    # R_45 = [ [cos(45), -sin(45), 0],
    #          [-sin(45), -cos(45), 0],
    #          [0, 0, -1] ]
    #
    # rotated_x = cos(45)*x + (-sin(45))*y + 0*z
    # rotated_y = -sin(45)*x + (-cos(45))*y + 0*z
    # rotated_z = 0*x + 0*y + (-1)*z
    #
    # Since y and z are 0, this simplifies to:
    # rotated_x = cos(45) * x_signal = (1/sqrt(2)) * x_signal
    # rotated_y = -sin(45) * x_signal = -(1/sqrt(2)) * x_signal
    # rotated_z = 0
    #
    # After differentiation:
    # rotated_dx = (1/sqrt(2)) * d[x_signal]/dt = 1/sqrt(2)
    # # rotated_dx = -(1/sqrt(2)) * d[x_signal]/dt = -1/sqrt(2)

    rotated_diffed_waveform = timeseries._postprocess_waveform(waveform, 45.0, dt)

    expected_waveform = np.zeros_like(waveform)
    expected_waveform[0] = np.reciprocal(np.sqrt(2))
    expected_waveform[1] = -expected_waveform[0]
    assert rotated_diffed_waveform == pytest.approx(expected_waveform, rel=0.005)


def test_waveform_postprocessing_rotation_90() -> None:
    """Further test of waveform rotation processing."""
    nstat = 1
    nt = 100
    # Waveform with a signal only in the x-component
    waveform = np.zeros(shape=(3, nstat, nt), dtype=np.float32)
    waveform[0, :, :] = np.arange(nt)

    rotated_diffed_waveform = timeseries._postprocess_waveform(waveform, 90.0, 1.0)

    # Expected output after rotation and differentiation
    # The x-component is now the y-component (and reflected)
    # The y-component is now the x-component
    expected_waveform = np.zeros_like(waveform)
    expected_waveform[1, :, :] = -np.ones(
        shape=(nstat, nt)
    )  # becomes reflected y component
    # Due to rotation, we need to reduce the tolerance
    assert rotated_diffed_waveform == pytest.approx(expected_waveform, abs=1e-6)


def test_waveform_postprocessing_differentiation() -> None:
    """Test complex differentiation case."""
    nstat = 1
    nt = 100
    dt = 0.01

    # Create a sinusoidal waveform
    t = np.arange(nt) * dt
    waveform = np.zeros(shape=(3, nstat, nt), dtype=np.float32)
    waveform[0, :, :] = np.sin(2 * np.pi * t)

    rotated_diffed_waveform = timeseries._postprocess_waveform(waveform, 0.0, dt)

    # Expected output is the derivative of the sine wave
    expected_waveform = np.zeros_like(waveform)
    expected_waveform[0, :, :] = 2 * np.pi * np.cos(2 * np.pi * t)

    assert rotated_diffed_waveform == pytest.approx(expected_waveform, rel=0.005)


NT = 10
NSTAT = 10


@given(inputs=st.lists(seis_file_data(nt=NT, nstat=NSTAT), min_size=1, max_size=5))
@settings(suppress_health_check=[HealthCheck.function_scoped_fixture])
def test_read_lf_seis_file_plural(inputs: list[tuple], tmp_path: Path) -> None:
    """Test read_lfseis_directory extracts all seis files and assigns correct metadata."""
    # Clear up old files because `tmp_path` is not renewed between hypothesis tests.
    for fp in tmp_path.glob("*seis*"):
        fp.unlink()

    _, header, _, _ = inputs[0]

    for i, input in enumerate(inputs):
        seis_file_bytes = make_seis_file(*input)
        seis_file_path = tmp_path / f"file_seis-{i}.e3d"
        with open(seis_file_path, "wb") as f:
            f.write(seis_file_bytes)

    dset = timeseries.read_lfseis_directory(tmp_path)
    n_real_stations = sum(
        int((stations["station"].str.strip("\x00") != "").sum())
        for _, _, stations, _ in inputs
    )
    assert len(dset.station) == n_real_stations
    assert dset.waveform.shape == (3, n_real_stations, header.nt)
    assert dset.attrs["dt"] == header.dt
    assert dset.attrs["resolution"] == header.resolution
    assert dset.attrs["rotation"] == header.rotation
    assert dset.attrs["units"] == "cm/s^2"


def test_read_lfseis_file_drops_empty_station_names(tmp_path: Path) -> None:
    """Test that padding stations with empty names are dropped."""
    nt = 4
    nstat = 4
    header = timeseries.LFSeisHeader(
        nstat=nstat, nt=nt, dt=0.005, resolution=0.1, rotation=0.0
    )
    stations = pd.DataFrame(
        {
            "x": np.arange(nstat, dtype=np.int32),
            "y": np.arange(nstat, dtype=np.int32),
            "z": np.zeros(nstat, dtype=np.int32),
            "lat": np.linspace(-43.0, -44.0, nstat, dtype=np.float32),
            "lon": np.linspace(172.0, 173.0, nstat, dtype=np.float32),
            "station": ["STA1", "", "STA3", ""],
        }
    )
    waveform = np.arange(nt * nstat * timeseries._N_COMP, dtype="<f4").reshape(
        (nt, nstat, timeseries._N_COMP)
    )
    seis_file_path = tmp_path / "file_seis-0.e3d"
    with open(seis_file_path, "wb") as f:
        f.write(make_seis_file("<", header, stations, waveform))

    dset = timeseries._read_lfseis_file(seis_file_path)

    keep = [0, 2]
    assert list(dset.station.values) == ["STA1", "STA3"]
    np.testing.assert_array_equal(dset["x"].values, stations["x"].values[keep])
    np.testing.assert_array_equal(dset["lat"].values, stations["lat"].values[keep])
    np.testing.assert_array_equal(
        dset["waveform"].values,
        np.transpose(waveform[:, keep, :3], (2, 1, 0)),
    )


def test_read_lfseis_directory_time_axis_length(tmp_path: Path) -> None:
    """Test the time axis has exactly nt points for a non-zero start_sec.

    With start_sec=0.3, dt=0.005 (float32) and nt=1546, a float-step
    ``np.arange`` produces nt + 1 time values.
    """
    nt = 1546
    nstat = 2
    header = timeseries.LFSeisHeader(
        nstat=nstat,
        nt=nt,
        dt=float(np.float32(0.005)),
        resolution=0.1,
        rotation=0.0,
    )
    stations = pd.DataFrame(
        {
            "x": np.array([0, 1], dtype=np.int32),
            "y": np.array([0, 1], dtype=np.int32),
            "z": np.array([0, 0], dtype=np.int32),
            "lat": np.array([-43.5, -43.6], dtype=np.float32),
            "lon": np.array([172.6, 172.7], dtype=np.float32),
            "station": ["STA1", "STA2"],
        }
    )
    waveform = np.zeros((nt, nstat, timeseries._N_COMP), dtype="<f4")
    with open(tmp_path / "file_seis-0.e3d", "wb") as f:
        f.write(make_seis_file("<", header, stations, waveform))

    start_sec = 0.3
    dset = timeseries.read_lfseis_directory(tmp_path, start_sec=start_sec)
    assert len(dset.time) == nt
    assert dset.time.values[0] == pytest.approx(start_sec)
    assert dset.time.values[-1] == pytest.approx(start_sec + (nt - 1) * header.dt)


@pytest.mark.parametrize(
    ("resolution", "dt", "expected_start_sec"),
    [
        # -3 / flo with flo = 0.5 / (5 * dx), i.e. -30 * dx.
        (0.1, 0.005, -3.0),
        (0.2, 0.01, -6.0),
        (0.4, 0.02, -12.0),
    ],
)
def test_read_lfseis_directory_start_sec(
    tmp_path: Path, resolution: float, dt: float, expected_start_sec: float
) -> None:
    """Test start_sec is -3 / flo at resolutions other than 0.1 km (issue #432)."""
    nt = 10
    header = timeseries.LFSeisHeader(
        nstat=1,
        nt=nt,
        dt=float(np.float32(dt)),
        resolution=float(np.float32(resolution)),
        rotation=0.0,
    )
    stations = pd.DataFrame(
        {
            "x": np.array([0], dtype=np.int32),
            "y": np.array([0], dtype=np.int32),
            "z": np.array([0], dtype=np.int32),
            "lat": np.array([-43.5], dtype=np.float32),
            "lon": np.array([172.6], dtype=np.float32),
            "station": ["STA1"],
        }
    )
    waveform = np.zeros((nt, 1, timeseries._N_COMP), dtype="<f4")
    with open(tmp_path / "file_seis-0.e3d", "wb") as f:
        f.write(make_seis_file("<", header, stations, waveform))

    dset = timeseries.read_lfseis_directory(tmp_path)
    start_sec = dset.attrs["start_sec"]
    assert start_sec == pytest.approx(expected_start_sec, rel=1e-5)
    # EMOD3D delays the source by a whole number of timesteps.
    assert start_sec / header.dt == pytest.approx(round(start_sec / header.dt))


def test_timeseries_to_text_full(tmp_path: Path) -> None:
    """
    Tests the function with a timeseries that is not an even multiple
    of values_per_line, ensuring both header and data lines are correct.
    """
    test_file = tmp_path / "output.txt"

    test_timeseries = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.123456, 8.987654])

    params = {
        "timeseries": test_timeseries,
        "filename": test_file,
        "dt": 0.01,
        "stat": "TEST",
        "comp": "090",
        "values_per_line": 6,
        "start_hr": 1,
        "start_min": 2,
        "start_sec": 3.4,
        "edist": 100.1,
        "az": 45.0,
        "baz": 225.0,
        "title": "This is a test title",
    }

    # Note: We use b"" for a bytes literal because the file is opened in "wb" mode.
    expected_output = b"""TEST       090 This is a test title
8  1.00000e-02 1 2  3.40000e+00  1.00100e+02  4.50000e+01  2.25000e+02
  1.00000e+00   2.00000e+00   3.00000e+00   4.00000e+00   5.00000e+00   6.00000e+00
  7.12346e+00   8.98765e+00
"""

    timeseries.timeseries_to_text(**params)

    assert test_file.exists()
    actual_output = test_file.read_bytes()

    assert actual_output.strip() == expected_output.strip()


def test_timeseries_to_text_empty(tmp_path: Path) -> None:
    """
    Tests the function with an empty timeseries to ensure it
    writes the header correctly and doesn't crash.
    """
    # 1. Arrange
    test_file = tmp_path / "empty.txt"
    test_timeseries = np.array([])

    params = {
        "timeseries": test_timeseries,
        "filename": test_file,
        "dt": 0.05,
        "stat": "EMPTY",
        "comp": "N",
        "title": "Empty Test",
    }

    # Expected output is just the header
    expected_output = b"""EMPTY        N Empty Test
0  5.00000e-02 0 0  0.00000e+00  0.00000e+00  0.00000e+00  0.00000e+00
"""

    timeseries.timeseries_to_text(**params)  # type: ignore

    assert test_file.exists()
    actual_output = test_file.read_bytes()

    assert actual_output == expected_output, f"Expected output differs: {actual_output}"


def test_timeseries_to_text_exact_multiple(tmp_path: Path) -> None:
    """
    Tests that a timeseries whose length is an exact multiple of
    values_per_line does not get a trailing blank line.
    """
    test_file = tmp_path / "multiple.txt"
    test_timeseries = np.arange(12, dtype=float)

    timeseries.timeseries_to_text(
        test_timeseries, test_file, 0.01, "STAT", "090", values_per_line=6
    )

    expected_output = (
        b"STAT       090 \n"
        b"12  1.00000e-02 0 0  0.00000e+00  0.00000e+00  0.00000e+00  0.00000e+00\n"
        b"  0.00000e+00   1.00000e+00   2.00000e+00"
        b"   3.00000e+00   4.00000e+00   5.00000e+00\n"
        b"  6.00000e+00   7.00000e+00   8.00000e+00"
        b"   9.00000e+00   1.00000e+01   1.10000e+01\n"
    )
    assert test_file.read_bytes() == expected_output


def test_lfseis_parser_invalid_file() -> None:
    """Test that ValueError is raised for invalid LFSeis file."""
    invalid_data = b"\x00\x00\x00\x00" * 100  # Create invalid file data

    with tempfile.TemporaryFile() as f:
        f.write(invalid_data)
        f.seek(0)
        with pytest.raises(
            ValueError, match="Handle does not read from an LFSeis file"
        ):
            _ = timeseries.LFSeisParser(f)  # Constructor triggers endianness detection


def test_read_lfseis_directory_no_files(tmp_path: Path) -> None:
    """Test that ValueError is raised when no LF seis files are found."""
    empty_dir = tmp_path / "empty_dir"
    empty_dir.mkdir()

    with pytest.raises(ValueError, match="No LF seis files found"):
        timeseries.read_lfseis_directory(empty_dir)


def test_read_lfseis_directory_skips_empty_files(tmp_path: Path) -> None:
    """Test that seis files with no stations are ignored when reading a directory."""
    valid_file = Path(__file__).parent / "R01_seis-00041.e3d"

    valid_dir = tmp_path / "valid"
    valid_dir.mkdir()
    shutil.copy(valid_file, valid_dir / valid_file.name)
    expected = timeseries.read_lfseis_directory(valid_dir)

    mixed_dir = tmp_path / "mixed"
    mixed_dir.mkdir()
    shutil.copy(valid_file, mixed_dir / valid_file.name)
    # Zero-byte file.
    (mixed_dir / "R01_seis-00000.e3d").touch()
    # File containing only nstat = 0.
    (mixed_dir / "R01_seis-00001.e3d").write_bytes(struct.pack("<i", 0))

    dset = timeseries.read_lfseis_directory(mixed_dir)
    xr.testing.assert_identical(dset, expected)


def test_read_lfseis_directory_only_empty_files(tmp_path: Path) -> None:
    """Test that ValueError is raised when every seis file has no stations."""
    (tmp_path / "R01_seis-00000.e3d").touch()
    (tmp_path / "R01_seis-00001.e3d").write_bytes(struct.pack("<i", 0))

    with pytest.raises(ValueError, match="No LF seis files found"):
        timeseries.read_lfseis_directory(tmp_path)
