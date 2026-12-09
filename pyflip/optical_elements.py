import torch.nn as nn
import torch
import numpy as np 
from pyflip.model_classes import OPDOffsetModule, LearnableGaussianBlur,FlatFieldingModule, DetSubPixShift,ShiftModule
from pyflip.dl_utils import crop_to, partial_MFT, shift_image_subpixel
import sys 
from mft_util import mft_matrix, mft, centred_axis

class DiffOpticalElement(nn.Module):
    def __init__(self, name=None):
        super().__init__()
        self.name = name
        self.optic_type = None

    def forward(self):
        # The forward function is called by calling the class itself.
        # DiffOpticalElement(input) = DiffOpticalElement.forward(input)
        pass


class DiffPupilOptic(DiffOpticalElement):
    """General class for a pupil plane optic: e.g. wavefront errors, amplitude transmissions,etc.
    
    """
    def __init__(self,name=None, opd=None, amplitude=None,wfe_offsets=None, axial_displacement=None, axial_sign=1.):
        super().__init__()
        self.name = name
        self.amplitude = amplitude
        self.opd = opd
        self.optic_type = 'pupil'
        self.axial_displacement = axial_displacement # Must be AxialDisplacement object
        self.axial_sign = axial_sign
        if wfe_offsets is None: 
            self.wfe_offsets = OPDOffsetModule(opd.shape[-2], opd.shape[-1])
        else:
            self.wfe_offsets = wfe_offsets

        self.pupil_shifts = ShiftModule(amplitude.shape[-2], amplitude.shape[-1])

    def forward(self,phasors, wls, normalize=False):
        # Phasors is the result of broadbandwavefront.get_phasors().
        # Ideally, that is run at the DiffOpticalSystem level, so these only need to
        # take in the phasors and do the math.
        # TODO: be more elegant about this, if it does not compromise speed.

        # Through OPD
        layer = self.wfe_offsets(self.opd)
        if self.axial_displacement is not None:
            layer = layer + self.axial_sign * self.axial_displacement()
        wfe = torch.exp(1j * layer.unsqueeze(0) * 2 * np.pi / wls.unsqueeze(1).unsqueeze(2))
        phasors = phasors * wfe
    
        # Through amplitude transmission
        new_phasor = phasors * self.pupil_shifts(self.amplitude)
        if normalize:
            denom = new_phasor.abs() ** 2
            denom = torch.sum(denom, dim=(-2, -1), keepdim=True) ** 0.5
        else:
            denom = 1.
        return new_phasor / denom
    

class DiffImageOptic(DiffOpticalElement):
    def __init__(self,name=None, amplitude=None):
        super().__init__()
        self.name =name
        self.amplitude = amplitude
        self.optic_type = 'image'

    def forward(self,phasor,npixels_in,oversample=2):
        # Phasors is the result of broadbandwavefront.get_phasors().
        # Ideally, that is run at the DiffOpticalSystem level, so these only need to
        # take in the phasors and do the math.
        # TODO: be more elegant about this, if it does not compromise speed.

        # Propagate wavefront to image plane. TODO: only transform if needed
        if oversample > 1:
            _npixels = (npixels_in * (oversample - 1)) // 2
            phasor = torch.nn.functional.pad(phasor, (_npixels, ) * 4)

        phasors = torch.fft.fftshift(torch.fft.ifft2(phasor), dim=[-2, -1])

        # Apply transmission (e.g., focal plaen mask)
        new_phasor = phasors * self.amplitude

        # Back to pupil plane and format. TODO: only transform if needed
        new_phasor = torch.fft.fft2(torch.fft.fftshift(new_phasor, dim=[-2, -1]))
        new_phasor = crop_to(new_phasor, npixels_in)

        return new_phasor
    

class DiffDetector(DiffOpticalElement):
    def __init__(self,args,oversample=2, name=None, num_det_px=80, shift_x=-0.12, shift_y=-0.11, device='cuda'):
        super().__init__()
        # Projects a broadbandwavefront phasor to a detetor, using the MFT algorithm
        self.name = name
        self.oversample = oversample
        self.optic_type = 'detector'

        # Unpack for MFT calculations
        (npixels, wavelengths, true_pixel_scale, psf_npix, psf_pixel_scale, focal_length, shift, pixel, inverse) = args

        self.num_det_px = num_det_px#npixels

        xmats, ymats, mults = [], [], []
        for i in range(len(wavelengths)):
            args = (npixels, wavelengths[i].item(), true_pixel_scale, psf_npix*self.oversample, psf_pixel_scale/self.oversample, focal_length, shift, pixel, inverse)
            x_mat, y_mat, mult = partial_MFT(*args)
            xmats.append(x_mat.to(torch.complex64)); ymats.append(y_mat.to(torch.complex64)); mults.append(torch.tensor(mult, dtype=torch.float32))
        self.x_mat = nn.Parameter(torch.stack(xmats), requires_grad=False).to(device)
        self.y_mat = nn.Parameter(torch.stack(ymats), requires_grad=False).to(device)
        self.mult = nn.Parameter(torch.stack(mults), requires_grad=False).to(device)

        # Extra detector effects
        self.subpixel_shift = DetSubPixShift(shift_x, shift_y)

        # 0th order brighter-fatter effect
        if self.oversample!=1:
            kernel_sigma = 0.28 * self.oversample
            kernel_size = round(4.0 * kernel_sigma)

            self.charge_diffusion = LearnableGaussianBlur(kernel_size=kernel_size, init_sigma=kernel_sigma)
        else:
            self.charge_diffusion = LearnableGaussianBlur()

        # Flat-fields
        self.detector_flat_field = FlatFieldingModule(self.num_det_px,self.num_det_px)

    def forward(self,phasors, broadbandwavefront):
        
        # The phasors do the math; broadbandwavefront provides some attributes

        phasor = (self.y_mat.transpose(-2, -1) @ phasors) @ self.x_mat

        phasor *= self.mult.view(1, 1, -1, 1, 1)
        w = (broadbandwavefront.peak_flux) ** 0.5
        out = (torch.abs(phasor) * w) ** 2 

        output = out * broadbandwavefront.wl_weights.view(1, 1, -1, 1, 1)

        output = self.charge_diffusion(output)

        if self.oversample != 1:
            output = torch.sum(torch.reshape(output, (1,len(broadbandwavefront.wl_weights),self.num_det_px,self.oversample,self.num_det_px,self.oversample)), (1,3,5))

        output = broadbandwavefront.flux_correction(output)

        output = self.subpixel_shift(output)

        output = self.detector_flat_field(output)

        return output
    
class DiffOpticalSystem(nn.Module):
    def __init__(self, name=None, optical_element_list = None, oversample = 2):
        super().__init__()
        self.name = name 
        # We want parameters to be in a dictionary that preserves key order
        if sys.version_info >= (3, 7):
            # Can use normal dictionary as it preserves key order
            element_dict = {}
            for element in optical_element_list:
                element_dict[element.name.replace(" ", "")] = element
        else:
            # have to use an OrderedDict
            from collections import OrderedDict
            element_dict = OrderedDict([(element.name.replace(" ", ""),element) for element in optical_element_list])
            print("Older than Python 3.7")
            

        #self.optical_system = nn.ModuleList(optical_element_list) # Assumes first optic is a pupil plane and last is a detector; TODO: make more flexible later
        self.optical_system = nn.ModuleDict(element_dict)
        self.oversample = oversample # Can in principle be different from the detector oversampling

    @property
    def free_parameters(self):
        return dict(self.named_parameters())

    def forward(self, broadbandwavefront):
        phasor = broadbandwavefront.get_phasors()
        normalize=True
        for key in self.optical_system.keys():
            element = self.optical_system[key]
            if element.optic_type == 'pupil':
                phasor = element(phasor, broadbandwavefront.wavelengths, normalize=normalize)
                normalize = False # Only normalize at the telescope aperture, first pupil optic
            elif element.optic_type == 'image':
                phasor = element(phasor,broadbandwavefront.npixels,oversample=self.oversample)
            elif element.optic_type == 'detector':
                self.total_psf_intensity = (phasor.abs() ** 2 * broadbandwavefront.wl_weights.view(-1, 1, 1)).sum()
                detector_image = element(phasor, broadbandwavefront)

        return detector_image


class AxialDisplacement(nn.Module):
    """Axial displacement of a focal plane mask, as optical path differences on the pupils around it.

    Moving the mask by dz is equivalent to adding -dz q to the OPD of the pupil before it and +dz q to the OPD of
    the pupil after it, with q = r^2 / (2 F^2) (paraxial Fresnel in ABCD form).

    Parameters
    ----------
    dz : float
        Displacement [m], positive in the direction of propagation.
    focal_length : float
        Focal length F [m] of the focus the mask sits at.
    pixel_scale : float
        Pupil sampling [m].
    npixels : int
        Number of pupil samples.
    offset : float
        Optical axis position relative to the array centre (npixels - 1) / 2 [samples]:
        0 for BabinetImageOptic, 0.5 for DiffImageOptic.
    fit : bool
        Fit dz.

    Attributes
    ----------
    dz : torch.nn.Parameter
        Displacement [m].
    q : torch.Tensor
        r^2 / (2 F^2), shape (npixels, npixels).
    """
    def __init__(self, dz, focal_length, pixel_scale, npixels, offset=0., fit=False, device='cuda'):
        super().__init__()
        x = centred_axis(npixels, pixel_scale, offset)
        q = (x[:, None]**2 + x[None, :]**2) / (2 * focal_length**2)
        self.register_buffer('q', q.to(torch.float32).to(device))
        self.dz = nn.Parameter(torch.tensor(float(dz), device=device), requires_grad=fit)

    def forward(self):
        return self.dz * self.q

class BabinetImageOptic(DiffOpticalElement):
    """Focal plane mask applied through Babinet's principle: E_out = E - T_back[m T[E]], with m
    the conjugate mask 1 - t sampled around the optical axis and T the matrix Fourier
    transform of the pupil field onto those samples (util.mft). With a mount (the rest of the mask: mask holder, ND
    squares), E in the first term is replaced by the field after the mount, applied on the FFT grid as in DiffImageOptic.

    Parameters
    ----------
    conjugate_mask : array_like
        1 - transmission, shape (N, N), optical axis on the centre sample.
    d_mask : float
        Sample spacing of the mask on the sky [rad].
    wavelengths : array_like
        Wavelengths [m], shape (n_wl,).
    pixel_scale : float
        Pupil sampling [m].
    npixels_in : int
        Number of pupil samples.
    mount : torch.Tensor, optional
        Amplitude transmission of the whole mask on the FFT grid of DiffImageOptic, shape (..., n_wl, M, M), e.g. the
        STPSF mask; the region covered by conjugate_mask is set clear, leaving the mount.

    Attributes
    ----------
    conjugate_mask : torch.Tensor
        The mask, shape (N, N).
    matrix : torch.Tensor
        Pupil to mask transforms, shape (n_wl, npixels_in, N).
    mult : torch.Tensor
        Normalisation of the transform there and back, (pixel_scale d_mask / wavelength)^2, shape (n_wl, 1, 1).
    mount : DiffImageOptic or None
        The mount on the FFT grid.
    """
    def __init__(self, conjugate_mask, d_mask, wavelengths, pixel_scale, npixels_in, mount=None, name=None, device='cuda'):
        super().__init__()
        self.name = name
        self.optic_type = 'image'
        conjugate_mask = torch.as_tensor(np.asarray(conjugate_mask), dtype=torch.float32)
        wavelengths = torch.as_tensor(np.asarray(wavelengths, dtype=np.float64))
        matrices = [mft_matrix(npixels_in, pixel_scale, conjugate_mask.shape[-1], d_mask, wavelength.item()) for wavelength in wavelengths]
        mult = (pixel_scale * d_mask / wavelengths)**2
        self.register_buffer('conjugate_mask', conjugate_mask.to(device))
        self.register_buffer('matrix', torch.stack(matrices).to(torch.complex64).to(device))
        self.register_buffer('mult', mult.to(torch.float32).view(-1, 1, 1).to(device))
        self.mount = None
        if mount is not None:
            M = mount.shape[-1]
            y, x = torch.meshgrid(*(torch.arange(M, dtype=torch.float64, device=mount.device) - M // 2,) * 2, indexing='ij')
            radius = torch.hypot(x, y) * (wavelengths.to(mount.device) / (M * pixel_scale)).view(-1, 1, 1)
            covered = radius < d_mask * (conjugate_mask.shape[-1] // 2)
            self.mount = DiffImageOptic(name='mount', amplitude=torch.where(covered, torch.ones_like(mount), mount))

    def forward(self, phasor, npixels_in, oversample=2):
        back = self.matrix.conj().transpose(-2, -1)
        focal = mft(phasor, self.matrix, self.matrix) * self.mult
        field = phasor if self.mount is None else self.mount(phasor, npixels_in, oversample)
        return field - mft(focal * self.conjugate_mask, back, back)