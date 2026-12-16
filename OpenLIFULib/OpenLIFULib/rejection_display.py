"""A read-only map of rejected standard sites in the phantom 3D view."""
import numpy as np
import qt
import slicer
import vtk

from OpenLIFULib.ellipsoid_display import remove_spot_model
from OpenLIFULib.steering_display import make_model


def site_mesh(sites):
    points = vtk.vtkPoints()
    for site in sites:
        points.InsertNextPoint(*site)
    cloud = vtk.vtkPolyData()
    cloud.SetPoints(points)
    sphere = vtk.vtkSphereSource()
    sphere.SetRadius(1.2)
    glyph = vtk.vtkGlyph3D()
    glyph.SetSourceConnection(sphere.GetOutputPort())
    glyph.SetInputData(cloud)
    glyph.ScalingOff()
    glyph.Update()
    return glyph.GetOutput()


class RejectionDisplay:
    def __init__(self, panel, controller):
        self.controller = controller
        self.review = None
        self.models = []
        self.locations = []
        self.box = qt.QGroupBox("No placement passed · review rejected sites")
        panel.layout.insertWidget(4, self.box)
        self.box.hide()
        layout = qt.QVBoxLayout(self.box)
        self.summary = qt.QLabel()
        self.summary.setWordWrap(True)
        self.summary.setTextFormat(qt.Qt.PlainText)
        layout.addWidget(self.summary)
        self.reference = qt.QPushButton("Find a single reference fit")
        self.reference.setToolTip("Keep all targets. Try 15° rolls at the original sites. Check the closed "
                                  "housing, full aperture, paths and steering for each target separately.")
        self.reference.clicked.connect(controller.search_reference)
        layout.addWidget(self.reference)
        self.show = qt.QCheckBox("Show rejected sites in 3D")
        self.show.setChecked(True)
        self.show.toggled.connect(controller.schedule)
        layout.addWidget(self.show)
        legend = qt.QLabel("Red · ear contact with centre reach    Grey · no centre in range    "
                           "Purple · centre in range, ear contact unconfirmed")
        legend.setWordWrap(True)
        layout.addWidget(legend)
        row = qt.QHBoxLayout()
        layout.addLayout(row)
        self.choice = qt.QComboBox()
        self.choice.setSizeAdjustPolicy(qt.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.choice.setMinimumContentsLength(16)
        row.addWidget(self.choice)
        self.jump = qt.QPushButton("Jump to slices")
        self.jump.clicked.connect(self.inspect)
        row.addWidget(self.jump)

    def inspect(self, *args):
        review, index = self.review, self.choice.currentIndex
        self.controller.refresh()
        if review and self.review is review and not self.box.isHidden() and 0 <= index < len(self.locations):
            slicer.modules.markups.logic().JumpSlicesToLocation(*self.locations[index], True)

    def remove_models(self):
        for model in self.models:
            remove_spot_model(model)
        self.models.clear()

    def clear(self):
        self.review = None
        self.box.hide()
        self.choice.clear()
        self.locations.clear()
        self.remove_models()

    def draw(self, nodes, visible):
        self.box.setVisible(visible)
        if not visible:
            self.remove_models()
            return
        self.reference.setVisible(bool(nodes) and self.review.poses is not None)
        self.reference.setEnabled(self.controller.planning.ui.virtualfitButton.isEnabled())
        result = self.review.result
        self.summary.setText(result.summary())
        locations = []
        labels = []
        for i in result.blocked:
            name = nodes[i].GetName() if nodes else f"Preview #{i+1}"
            labels.append(f"Blocked · {name}")
            locations.append(self.review.points[i])
        contact = np.isfinite(result.ear_hits[:, 0])
        if contact.any():
            labels.append("Example housing contact with ear mask")
            locations.append(result.ear_hits[np.flatnonzero(contact)[0]])
        if self.choice.count != len(labels) or any(
                self.choice.itemText(i) != label for i, label in enumerate(labels)):
            self.choice.clear()
            for label in labels:
                self.choice.addItem(label)
        self.locations = locations
        self.choice.setVisible(bool(labels))
        self.jump.setVisible(bool(labels))
        if not self.show.checked:
            self.remove_models()
            return
        if self.models and all(model.GetScene() and model.GetDisplayNode() for model in self.models):
            return
        self.remove_models()
        reaches = result.counts > 0
        for mask, category, color in (
                (~reaches, "no centre in range", (.55, .60, .66)),
                (reaches & ~contact, "ear contact unconfirmed", (.7, .34, 1.)),
                (reaches & contact, "ear contact", (1., .12, .09))):
            if mask.any():
                model = make_model("Rejected sites · " + category, color, 1.)
                self.models.append(model)
                model.GetDisplayNode().SetVisibility2D(False)
                model.SetAndObservePolyData(site_mesh(result.sites[mask]))
