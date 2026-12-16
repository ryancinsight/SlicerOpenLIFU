"""Isolated database initialization and widget tests for Slicer."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import slicer
from slicer.util import VTKObservationMixin

from OpenLIFUDatabase import OpenLIFUDatabaseLogic, OpenLIFUDatabaseParameterNode, OpenLIFUDatabaseWidget


class ParameterObserverTest(unittest.TestCase):
    def test_repeated_visits_replacement_and_cleanup(self):
        # Exercise real MRML observers without opening the application database.
        widget = OpenLIFUDatabaseWidget.__new__(OpenLIFUDatabaseWidget)
        VTKObservationMixin.__init__(widget)
        widget._parameterNode = widget._parameterNodeGuiTag = None
        widget.ui = SimpleNamespace()
        widget.logic = Mock()
        widget.updateParametersFromSettings = Mock()
        widget.updateSettingFromParameter = Mock()
        widget.updateAll = Mock()
        first = slicer.vtkMRMLScriptedModuleNode()
        second = slicer.vtkMRMLScriptedModuleNode()
        widget.logic.getParameterNode.side_effect = lambda: OpenLIFUDatabaseParameterNode(first)
        for _ in range(8):
            widget.enter()
            widget.exit()
        widget.enter()
        widget.updateAll.reset_mock()
        first.Modified()
        widget.updateAll.assert_called_once_with()
        widget.setParameterNode(OpenLIFUDatabaseParameterNode(second))
        widget.updateAll.reset_mock()
        first.Modified()
        widget.updateAll.assert_not_called()
        second.Modified()
        widget.updateAll.assert_called_once_with()
        widget.cleanup()
        widget.cleanup()
        widget.updateAll.reset_mock()
        second.Modified()
        widget.updateAll.assert_not_called()
        self.assertIsNone(widget._parameterNode)


class DatabaseLifecycleTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.template = self.root / "template"
        for name in ("subjects", "transducers", "users", "protocols"):
            folder = self.template / name
            folder.mkdir(parents=True)
            (folder / f"{name}.json").write_text("[]")
        module = patch("OpenLIFUDatabase.slicer.util.getModuleWidget")
        module.start().return_value.resourcePath.return_value = str(self.template)
        self.addCleanup(module.stop)
        permissions = patch("OpenLIFUDatabase.os.system", return_value=0)
        permissions.start()
        self.addCleanup(permissions.stop)

    def test_new_and_empty_destinations(self):
        for name in ("new", "empty"):
            dest = self.root / name
            if name == "empty":
                dest.mkdir()
            OpenLIFUDatabaseLogic.copy_preinitialized_database(dest)
            self.assertTrue(OpenLIFUDatabaseLogic.path_is_openlifu_database_root(dest))

    def test_partial_database_is_untouched(self):
        dest = self.root / "partial"
        existing = dest / "subjects" / "subjects.json"
        existing.parent.mkdir(parents=True)
        existing.write_text('["retained"]')
        with self.assertRaises(FileExistsError):
            OpenLIFUDatabaseLogic.copy_preinitialized_database(dest)
        self.assertEqual(existing.read_text(), '["retained"]')
        self.assertEqual(list(dest.iterdir()), [existing.parent])

    def test_incomplete_template_rejected_before_writing(self):
        missing = self.template / "protocols" / "protocols.json"
        missing.unlink()
        missing.mkdir()
        self.assertFalse(OpenLIFUDatabaseLogic.path_is_openlifu_database_root(self.template))
        dest = self.root / "new"
        with self.assertRaises(FileNotFoundError):
            OpenLIFUDatabaseLogic.copy_preinitialized_database(dest)
        self.assertFalse(dest.exists())

    def test_blank_selection_never_uses_working_directory(self):
        widget = Mock()
        widget.ui.databaseDirectoryLineEdit.currentPath = ""
        with patch("OpenLIFUDatabase.slicer.util.errorDisplay"), self.assertRaisesRegex(ValueError, "directory"):
            OpenLIFUDatabaseWidget.onLoadDatabaseClicked(widget, checked=True)
        widget.logic.load_database.assert_not_called()
        widget.logic.copy_preinitialized_database.assert_not_called()
