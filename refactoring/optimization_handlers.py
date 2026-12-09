import numpy as np 
import torch 

def scale_axial_displacement_grad(instrument, scale):
    """Multiply the gradient of a fitted focal plane mask displacement (instrument.axial_displacement.dz) by scale."""
    axial_displacement = getattr(instrument, 'axial_displacement', None)
    if axial_displacement is not None and axial_displacement.dz.grad is not None:
        axial_displacement.dz.grad *= scale


# basic handler assuming the simplest scene, default instrument parameters, and default parameter names
def default_stages(instrument, wavefront, stage_number, stage_cutoffs = [600, 3500, 5500, 6100, 11000]):
    # Zero-out gradients of parameters we are not optimizing per stage
    # Technically we don't need to multiply by 1, but keep for now for clarity and see if it slows down the code too much
    if stage_number < stage_cutoffs[0]:
        # Only fit star position
        wavefront.angles_offset.grad*=1.
        instrument.optical_system.JWSTPrimary.wfe_offsets.grid.grad*= 0.
        instrument.optical_system.NIRCamLyotstop.wfe_offsets.grid.grad*= 0.
        instrument.optical_system.NIRCamdetector.detector_flat_field.grid.grad*= 0.
        scale_axial_displacement_grad(instrument, 0.0)
    
    elif stage_number > stage_cutoffs[0] and stage_number < stage_cutoffs[1]:
        # Stop fitting position and flux; only fit OPDs
        wavefront.angles_offset.grad*=0.
        instrument.optical_system.JWSTPrimary.wfe_offsets.grid.grad*= 1.
        instrument.optical_system.NIRCamLyotstop.wfe_offsets.grid.grad*= 1.
        instrument.optical_system.NIRCamdetector.detector_flat_field.grid.grad*= 0.
        scale_axial_displacement_grad(instrument, 1.0)

    elif stage_number > stage_cutoffs[1] and stage_number < stage_cutoffs[2]:
        # Fit OPDs and detector flats
        wavefront.angles_offset.grad*=0
        instrument.optical_system.JWSTPrimary.wfe_offsets.grid.grad*= 1.
        instrument.optical_system.NIRCamLyotstop.wfe_offsets.grid.grad*= 1.
        instrument.optical_system.NIRCamdetector.detector_flat_field.grid.grad*= 1.
        scale_axial_displacement_grad(instrument, 1.0)
    
    elif stage_number > stage_cutoffs[2] and stage_number < stage_cutoffs[3]:
        # Now we should be on the science star, so again only fit star position
        wavefront.angles_offset.grad*=1.
        instrument.optical_system.JWSTPrimary.wfe_offsets.grid.grad*= 0.
        instrument.optical_system.NIRCamLyotstop.wfe_offsets.grid.grad*= 0.
        instrument.optical_system.NIRCamdetector.detector_flat_field.grid.grad*= 0.
        scale_axial_displacement_grad(instrument, 0.0)

    elif stage_number > stage_cutoffs[3]:
        # Fitting only one OPD in science star, and stop fitting position
        wavefront.angles_offset.grad*=0.
        instrument.optical_system.JWSTPrimary.wfe_offsets.grid.grad*= 0.
        instrument.optical_system.NIRCamLyotstop.wfe_offsets.grid.grad*= 1.
        instrument.optical_system.NIRCamdetector.detector_flat_field.grid.grad*= 0.
        scale_axial_displacement_grad(instrument, 0.0)
