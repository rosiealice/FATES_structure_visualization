"""Tests for restart discovery across run and archive directories."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

import netCDF4

from plot_restart_canopy_3d import read_wood_product
from plot_restart_canopy_gif import find_restarts, read_frame


class RestartDiscoveryTests(unittest.TestCase):
    def test_merge_archive_and_run_with_settled_run_precedence(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            noresm, archive = root / "noresm", root / "archive"
            run = noresm / "site_retry1" / "run"
            rest = archive / "site_retry1" / "rest"
            run.mkdir(parents=True)

            def restart(folder, date, old=True):
                folder.mkdir(parents=True, exist_ok=True)
                path = folder / f"case.clm2_0001.r.{date}.nc"
                path.touch()
                if old:
                    os.utime(path, (time.time() - 300, time.time() - 300))
                return path

            first = restart(rest / "1851", "1851-01-01-00000")
            archived = restart(rest / "1852", "1852-01-01-00000")
            run_duplicate = restart(run, "1852-01-01-00000")
            fallback = restart(rest / "1853", "1853-01-01-00000")
            restart(run, "1853-01-01-00000", old=False)
            case, found = find_restarts(run, 1, archive)
            self.assertEqual(case, "case")
            self.assertEqual(found, [("1851-01-01-00000", first),
                                     ("1852-01-01-00000", run_duplicate),
                                     ("1853-01-01-00000", fallback)])
            self.assertNotEqual(run_duplicate, archived)

    def test_custom_run_does_not_read_unrelated_archive(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            run = root / "custom" / "site" / "run"
            archived = root / "archive" / "site" / "rest" / "1851"
            run.mkdir(parents=True)
            archived.mkdir(parents=True)
            path = archived / "case.clm2_0001.r.1851-01-01-00000.nc"
            path.touch()
            os.utime(path, (time.time() - 300, time.time() - 300))
            self.assertEqual(find_restarts(run, 1), (None, []))
            self.assertEqual(find_restarts(run, 1, root / "archive"),
                             ("case", [("1851-01-01-00000", path)]))

    def test_invalid_input_paths_raise(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaises(FileNotFoundError):
                find_restarts(root / "missing", 1)
            with self.assertRaises(FileNotFoundError):
                find_restarts(root, 1, root / "missing")
            with self.assertRaises(ValueError):
                find_restarts(root, 1, root)


class RestartFrameTests(unittest.TestCase):
    def test_one_open_for_all_frame_data_and_wood_product(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "restart.nc"
            with netCDF4.Dataset(path, "w") as ds:
                ds.createDimension("slots", 2)
                ds.createDimension("site", 1)
                ds.createVariable("fates_PatchesPerSite", "i4", ("site",))[:] = [1]
                ds.createVariable("prod100c_g", "f8", ("site",))[:] = [48.5]
                for name, dtype, values in (
                    ("fates_CohortsPerPatch", "i4", [2, -1]),
                    ("fates_age", "f8", [5, 0]),
                    ("fates_pft", "i4", [2, 12]),
                    ("fates_height", "f8", [10, 1]),
                    ("fates_nplant", "f8", [5, 5]),
                    ("fates_area", "f8", [10, 0]),
                    ("fates_cohort_area", "f8", [4, 6]),
                    ("fates_canopy_layer", "i4", [1, 1]),
                    ("fates_patchdistturbcat", "i4", [2, -1]),
                    ("fates_nocomp_pft_label", "i4", [12, -1]),
                ):
                    ds.createVariable(name, dtype, ("slots",))[:] = values
            dataset = netCDF4.Dataset
            with patch("netCDF4.Dataset", wraps=dataset) as opener:
                frame, wood = read_frame(path, extra_reader=read_wood_product)
                self.assertEqual(opener.call_count, 1)
            self.assertEqual(wood, 48.5)
            self.assertEqual([point[3] for point in frame[0]], [2, 12])
            self.assertEqual(frame[1:], ([(1, 5.0, 10.0)], {1: 2}, {1: 12}))
            with patch("netCDF4.Dataset", wraps=dataset) as opener:
                self.assertEqual(read_frame(path), frame)
                self.assertEqual(opener.call_count, 1)

            def changed_file(path, *, dataset):
                os.utime(path, ns=(path.stat().st_atime_ns, path.stat().st_mtime_ns + 1_000_000))

            with self.assertRaisesRegex(RuntimeError, "restart changed during read"):
                read_frame(path, extra_reader=changed_file)


if __name__ == "__main__":
    unittest.main()
