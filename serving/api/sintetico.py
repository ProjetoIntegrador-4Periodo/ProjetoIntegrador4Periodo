"""DICOMs sintéticos de mamografia, para testes e para a verificação ponta a ponta.

Uma meia-elipse clara encostada numa borda, com textura e um marcador fora da
mama. Não há dado de paciente nem imagem real.
"""

from __future__ import annotations

import io

import numpy as np
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

SOP_MAMOGRAFIA = "1.2.840.10008.5.1.4.1.1.1.2"  # Digital Mammography X-Ray Image - For Presentation


def pixels_mama(altura: int, largura: int, parede_a_direita: bool, semente: int) -> np.ndarray:
    rng = np.random.default_rng(semente)
    yy, xx = np.mgrid[:altura, :largura]
    x = (largura - 1 - xx) if parede_a_direita else xx
    dentro = ((yy - altura / 2) / (altura * 0.42)) ** 2 + (x / (largura * 0.7)) ** 2 <= 1
    tecido = 1800 + 900 * np.exp(-(((yy - altura * 0.45) / (altura * 0.15)) ** 2)) * (
        x < largura * 0.4
    )
    ruido = rng.normal(0, 120, (altura, largura))
    imagem = np.where(dentro, tecido + ruido, 40 + rng.normal(0, 4, (altura, largura)))
    lado = slice(largura - 60, largura - 20) if not parede_a_direita else slice(20, 60)
    imagem[30:70, lado] = 4000  # marcador "L CC"
    return np.clip(imagem, 0, 4095).astype(np.uint16)


def dicom_sintetico(
    lateralidade: str | None = "L",
    projecao: str | None = "CC",
    modalidade: str | None = "MG",
    paciente: str = "SINTETICO-1",
    altura: int = 1200,
    largura: int = 900,
    quadros: int = 1,
    semente: int = 0,
    pixels: np.ndarray | None = None,
) -> bytes:
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = SOP_MAMOGRAFIA
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian

    ds = FileDataset(None, {}, file_meta=meta, preamble=b"\0" * 128)
    ds.SOPClassUID = SOP_MAMOGRAFIA
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.PatientID = paciente
    if modalidade:
        ds.Modality = modalidade
    if lateralidade:
        ds.ImageLaterality = lateralidade
    if projecao:
        ds.ViewPosition = projecao
    ds.PresentationIntentType = "FOR PRESENTATION"
    ds.ImagerPixelSpacing = [0.1, 0.1]

    if pixels is None:
        pixels = pixels_mama(altura, largura, parede_a_direita=lateralidade == "R", semente=semente)
    if quadros > 1:
        ds.NumberOfFrames = quadros
        pixels = np.stack([pixels] * quadros)
    ds.Rows, ds.Columns = pixels.shape[-2:]
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = 16
    ds.BitsStored = 12
    ds.HighBit = 11
    ds.PixelRepresentation = 0
    ds.WindowCenter = 2048
    ds.WindowWidth = 4096
    ds.PixelData = pixels.tobytes()

    saida = io.BytesIO()
    ds.save_as(saida, enforce_file_format=True)
    return saida.getvalue()
