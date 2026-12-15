"""Temporary, non-interactive ellipsoid surfaces for phantom overlays."""
import slicer
import vtk


def ellipsoid_mesh(points, diameters):
    """Instance one RAS-aligned surface per centre with full X/Y/Z spans in mm."""
    sphere = vtk.vtkSphereSource()
    sphere.SetRadius(0.5)
    sphere.SetThetaResolution(24)
    sphere.SetPhiResolution(17)
    transform = vtk.vtkTransform()
    transform.Scale(*diameters)
    shape = vtk.vtkTransformPolyDataFilter()
    shape.SetTransform(transform)
    shape.SetInputConnection(sphere.GetOutputPort())

    centres = vtk.vtkPoints()
    for point in points:
        centres.InsertNextPoint(*point)
    data = vtk.vtkPolyData()
    data.SetPoints(centres)
    glyphs = vtk.vtkGlyph3D()
    glyphs.SetInputData(data)
    glyphs.SetSourceConnection(shape.GetOutputPort())
    glyphs.ScalingOff()
    glyphs.OrientOff()
    glyphs.Update()
    return glyphs.GetOutput()


def remove_spot_model(model):
    if model and model.GetScene() and not slicer.mrmlScene.IsClosing():
        display = model.GetDisplayNode()
        slicer.mrmlScene.RemoveNode(model)
        if display and display.GetScene():
            slicer.mrmlScene.RemoveNode(display)


def spot_model(name, mesh, highlight=False):
    """Use actual slice intersections, with fainter surfaces around the selection."""
    model = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLModelNode", name)
    try:
        model.SetSaveWithScene(False)
        model.SetSelectable(False)
        model.SetHideFromEditors(True)
        model.SetAndObservePolyData(mesh)
        model.CreateDefaultDisplayNodes()
        display = model.GetDisplayNode()
        display.SetSaveWithScene(False)
        display.SetColor(*((1.0, 0.95, 0.15) if highlight else (0.35, 1.0, 0.46)))
        display.SetOpacity(0.95 if highlight else 0.16)
        display.SetVisibility2D(True)
        display.SetSliceDisplayModeToIntersection()
        display.SetSliceIntersectionThickness(2 if highlight else 1)
        display.SetSliceIntersectionOpacity(1.0 if highlight else 0.42)
        return model
    except Exception:
        remove_spot_model(model)
        raise
