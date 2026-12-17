#-----------------------------------------------------------------------------
set(MODULE_NAME OpenLIFULib)

#-----------------------------------------------------------------------------
set(MODULE_PYTHON_SCRIPTS
  OpenLIFULib/__init__.py
  OpenLIFULib/class_definition_widgets.py
  OpenLIFULib/util.py
  OpenLIFULib/guided_mode_util.py
  OpenLIFULib/user_account_mode_util.py
  OpenLIFULib/lazyimport.py
  OpenLIFULib/parameter_node_utils.py
  OpenLIFULib/registered_overlay.py
  OpenLIFULib/reference_fit.py
  OpenLIFULib/rejected_sites.py
  OpenLIFULib/rejection_display.py
  OpenLIFULib/overlay_sampling.py
  OpenLIFULib/steering_geometry.py
  OpenLIFULib/water_response.py
  OpenLIFULib/pressure_envelope.py
  OpenLIFULib/steering_display.py
  OpenLIFULib/phantom_coverage.py
  OpenLIFULib/phantom_placement.py
  OpenLIFULib/placement_tool.py
  OpenLIFULib/surface_drag.py
  OpenLIFULib/placement_session.py
  OpenLIFULib/placement_region.py
  OpenLIFULib/placement_search.py
  OpenLIFULib/ear_screen.py
  OpenLIFULib/element_paths.py
  OpenLIFULib/housing_geometry.py
  OpenLIFULib/ear_landmarks.py
  OpenLIFULib/ear_segmentation.py
  OpenLIFULib/ct_air.py
  OpenLIFULib/ct_ear_review.py
  OpenLIFULib/orbit_regions.py
  OpenLIFULib/ear_review.py
  OpenLIFULib/phantom_simulation.py
  OpenLIFULib/ellipsoid_display.py
  OpenLIFULib/overlay_preview.py
  OpenLIFULib/session.py
  OpenLIFULib/session_load_cache.py
  OpenLIFULib/transducer.py
  OpenLIFULib/targets.py
  OpenLIFULib/target_shapes.py
  OpenLIFULib/simulation.py
  OpenLIFULib/solution.py
  OpenLIFULib/algorithm_input_widget.py
  OpenLIFULib/coordinate_system_utils.py
  OpenLIFULib/photoscan.py
  OpenLIFULib/virtual_fit_results.py
  OpenLIFULib/transform_conversion.py
  OpenLIFULib/transducer_tracking_results.py
  OpenLIFULib/skinseg.py
  OpenLIFULib/transducer_tracking_wizard_utils.py
  OpenLIFULib/events.py
  OpenLIFULib/notifications.py
  OpenLIFULib/volume_thresholding.py
  OpenLIFULib/install_asset_dialog.py
)

if(OpenLIFU_DEV_WHEEL)
  # Keep the wheel beside its requirements for offline reinstallation.
  set(_resources "${CMAKE_BINARY_DIR}/${Slicer_QTSCRIPTEDMODULES_LIB_DIR}/OpenLIFULib/Resources")
  get_filename_component(_wheel "${OpenLIFU_DEV_WHEEL}" NAME)
  configure_file("${OpenLIFU_DEV_WHEEL}" "${_resources}/${_wheel}" COPYONLY)
  configure_file("${OpenLIFU_REQUIREMENTS}" "${_resources}/python-requirements.txt" COPYONLY)
  set(MODULE_PYTHON_RESOURCES "")
else()
  set(MODULE_PYTHON_RESOURCES OpenLIFULib/Resources/python-requirements.txt)
endif()

#-----------------------------------------------------------------------------
slicerMacroBuildScriptedModule(
  NAME ${MODULE_NAME}
  SCRIPTS ${MODULE_PYTHON_SCRIPTS}
  RESOURCES ${MODULE_PYTHON_RESOURCES}
  )
