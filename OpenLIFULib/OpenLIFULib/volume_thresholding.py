"""Volume thresholding tools"""

import logging
import numpy as np
from typing import Tuple
import vtk
import slicer
from slicer import vtkMRMLScalarVolumeNode
from OpenLIFULib.util import BusyCursor
from OpenLIFULib.lazyimport import openlifu_lz

def cast_volume_to_float(volume_node:vtkMRMLScalarVolumeNode) -> None:
    """Converts a volume node to float, replacing the underlying vtkImageData."""
    image_cast = vtk.vtkImageCast()
    image_cast.SetInputData(volume_node.GetImageData())
    # Float32 exactly represents every 8/16-bit integer and the extra
    # background value. Wider inputs still require double precision.
    dtype = slicer.util.arrayFromVolume(volume_node).dtype
    if dtype.kind in "iu" and dtype.itemsize <= 2:
        image_cast.SetOutputScalarTypeToFloat()
    else:
        image_cast.SetOutputScalarTypeToDouble()
    image_cast.Update()
    volume_node.SetAndObserveImageData(image_cast.GetOutput())

    # I am not certain that the display node will know to update itself to handle the new image data type,
    # so I hope poking `CreateDefaultDisplayNodes` here makes it do the right thing. If it's not needed then it's harmless anyway:
    volume_node.CreateDefaultDisplayNodes()

def threshold_volume_by_foreground_mask(volume_node:vtkMRMLScalarVolumeNode) -> np.ndarray:
    """Compute the foreground mask for a loaded volume and threshold the volume to strip out the background.
    This modifies the values of the background region in the volume and sets them to 1 less than the minimum value in the volume.
    This way we can simply enable volume thresholding to remove
    It can take a moment to actually compute the foreground mask.

    Returns foreground mask. The array is in correspondence with what you'd get from slicer.util.arrayFromVolume on the volume node.
    """
    volume_array = slicer.util.arrayFromVolume(volume_node)
    from OpenLIFULib.session_load_cache import foreground_mask as cached_foreground_mask
    foreground_mask = cached_foreground_mask(volume_array, openlifu_lz().seg.skinseg)
    if not isinstance(foreground_mask, np.ndarray) or foreground_mask.dtype != np.bool_ or foreground_mask.shape != volume_array.shape:
        raise ValueError("Expected a boolean foreground mask matching the volume dimensions.")
    # Subtract in Python so the sentinel cannot wrap in the source dtype.
    volume_array_min = volume_array.min().item()
    background_value = volume_array_min - 1
    if volume_array.dtype.kind in "iu" and background_value < np.iinfo(volume_array.dtype).min:
        logging.info("Casting volume to float for the sake of `threshold_volume_by_foreground_mask`.")
        cast_volume_to_float(volume_node)
        volume_array = slicer.util.arrayFromVolume(volume_node)

    volume_array[~foreground_mask] = background_value
    slicer.util.arrayFromVolumeModified(volume_node)
    volume_node.GetDisplayNode().SetThreshold(volume_array_min,volume_array.max())
    volume_node.GetDisplayNode().SetApplyThreshold(1)
    volume_node.GetDisplayNode().SetAutoThreshold(0)
    return foreground_mask

def load_volume_and_threshold_background(volume_filepath) -> Tuple[vtkMRMLScalarVolumeNode, np.ndarray]:
    """Load a volume node from file, and also set the background values to a certain value that can be threshoded out, and threshold it out.
    Returns the loaded volume node, as well as the foreground mask array. 
    The foreground mask array is in correspondence with what you'd get from slicer.util.arrayFromVolume on the volume node.
    """
    # Leave the current selection alone until the new volume is ready.
    volume_node = slicer.util.loadVolume(volume_filepath, properties={"show": False})
    try:
        with BusyCursor():
            foreground_mask = threshold_volume_by_foreground_mask(volume_node)
    except Exception:
        slicer.mrmlScene.RemoveNode(volume_node)
        raise
    logic = slicer.app.applicationLogic()
    logic.GetSelectionNode().SetReferenceActiveVolumeID(volume_node.GetID())
    logic.PropagateVolumeSelection()
    return volume_node, foreground_mask
