"""Leitura dos metadados do DICOM e as checagens de domínio antes da análise.

Nada de identificador de paciente sai daqui: o PatientID só vira um hash curto
para conferir que todos os arquivos do exame são da mesma pessoa (RNF-10).
"""

from __future__ import annotations

import hashlib
import io
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import pydicom
from pydicom.errors import InvalidDicomError

Severidade = Literal["info", "atencao", "fora_do_dominio"]

PROJECOES_VALIDADAS = ("CC", "MLO")
# Breast Tomosynthesis Image Storage e Breast Projection X-Ray Image Storage (DBT).
SOP_TOMOSSINTESE = {
    "1.2.840.10008.5.1.4.1.1.13.1.3",
    "1.2.840.10008.5.1.4.1.1.13.1.4",
    "1.2.840.10008.5.1.4.1.1.13.1.5",
}


@dataclass
class Aviso:
    codigo: str
    mensagem: str
    severidade: Severidade = "atencao"


@dataclass
class Vista:
    """Um arquivo enviado: metadados, o que foi informado e o que impede a análise."""

    id: str
    arquivo: str
    tamanho_bytes: int
    sha256: str
    lateralidade: str | None = None
    projecao: str | None = None
    # "dicom" quando veio das tags; "usuario" quando foi informado ou corrigido na tela.
    origem_lateralidade: str | None = None
    origem_projecao: str | None = None
    modalidade: str | None = None
    fabricante: str | None = None
    linhas: int | None = None
    colunas: int | None = None
    sop_instance_uid: str | None = None
    paciente_hash: str | None = None
    # Impedem a análise desta imagem.
    bloqueios: list[Aviso] = field(default_factory=list)
    # Não impedem, mas aparecem no resultado.
    avisos: list[Aviso] = field(default_factory=list)

    @property
    def analisavel(self) -> bool:
        return not self.bloqueios

    def publico(self) -> dict[str, Any]:
        dados = asdict(self)
        # O sha256 do arquivo fica (reprodutibilidade, RD-25); os UIDs e o paciente, não.
        for interno in ("sop_instance_uid", "paciente_hash"):
            dados.pop(interno)
        dados["analisavel"] = self.analisavel
        return dados


def _texto(ds: pydicom.Dataset, palavra: str) -> str | None:
    valor = ds.get(palavra)
    if valor is None:
        return None
    texto = str(valor).strip().upper()
    return texto or None


def ler_dataset(conteudo: bytes, com_pixels: bool = True) -> pydicom.Dataset:
    return pydicom.dcmread(io.BytesIO(conteudo), stop_before_pixels=not com_pixels, force=False)


def lateralidade_das_tags(ds: pydicom.Dataset) -> str | None:
    for palavra in ("ImageLaterality", "Laterality", "FrameLaterality"):
        valor = _texto(ds, palavra)
        if valor in ("L", "R"):
            return valor
    return None


def projecao_das_tags(ds: pydicom.Dataset) -> str | None:
    valor = _texto(ds, "ViewPosition")
    if valor:
        return valor
    # Alguns aparelhos só preenchem a ViewCodeSequence (SNOMED/DCM: "cranio-caudal").
    for item in ds.get("ViewCodeSequence", []):
        significado = str(item.get("CodeMeaning", "")).lower()
        if "medio-lateral oblique" in significado or "mediolateral oblique" in significado:
            return "MLO"
        if "cranio-caudal" in significado and "exaggerated" not in significado:
            return "CC"
    return None


def inspecionar(id_vista: str, arquivo: str, conteudo: bytes) -> Vista:
    """Lê só o cabeçalho e devolve a vista com bloqueios e avisos de domínio."""
    vista = Vista(
        id=id_vista,
        arquivo=arquivo,
        tamanho_bytes=len(conteudo),
        sha256=hashlib.sha256(conteudo).hexdigest(),
    )
    try:
        ds = ler_dataset(conteudo, com_pixels=False)
    except (InvalidDicomError, EOFError, ValueError, TypeError) as erro:
        vista.bloqueios.append(
            Aviso("nao_dicom", f"O arquivo não é um DICOM legível ({type(erro).__name__}).")
        )
        return vista

    vista.modalidade = _texto(ds, "Modality")
    vista.fabricante = str(ds.get("Manufacturer", "")).strip() or None
    vista.linhas = int(ds.Rows) if "Rows" in ds else None
    vista.colunas = int(ds.Columns) if "Columns" in ds else None
    vista.sop_instance_uid = str(ds.get("SOPInstanceUID", "")) or None
    paciente = str(ds.get("PatientID", "")).strip()
    vista.paciente_hash = hashlib.sha256(paciente.encode()).hexdigest()[:12] if paciente else None

    vista.lateralidade = lateralidade_das_tags(ds)
    vista.origem_lateralidade = "dicom" if vista.lateralidade else None
    vista.projecao = projecao_das_tags(ds)
    vista.origem_projecao = "dicom" if vista.projecao else None

    file_meta = getattr(ds, "file_meta", None)
    tem_pixels = "PixelData" in ds or "FloatPixelData" in ds or "DoubleFloatPixelData" in ds
    # stop_before_pixels para antes do PixelData: conferimos pelo tamanho declarado.
    if not tem_pixels and not (vista.linhas and vista.colunas):
        vista.bloqueios.append(Aviso("sem_imagem", "O DICOM não contém imagem."))

    sop = str(
        ds.get("SOPClassUID", "") or (file_meta and file_meta.get("MediaStorageSOPClassUID", ""))
    )
    quadros = int(ds.get("NumberOfFrames", 1) or 1)
    if sop in SOP_TOMOSSINTESE or quadros > 1:
        vista.bloqueios.append(
            Aviso(
                "tomossintese",
                "Tomossíntese ou imagem com vários quadros: o modelo foi validado só em mamografia 2D.",
                "fora_do_dominio",
            )
        )

    if vista.modalidade and vista.modalidade != "MG":
        vista.bloqueios.append(
            Aviso(
                "modalidade",
                f"Modalidade {vista.modalidade}: o modelo foi validado só em mamografia (MG).",
                "fora_do_dominio",
            )
        )
    elif not vista.modalidade:
        vista.avisos.append(
            Aviso("modalidade_ausente", "O DICOM não informa a modalidade; assumida mamografia.")
        )

    if _texto(ds, "PresentationIntentType") == "FOR PROCESSING":
        vista.avisos.append(
            Aviso(
                "imagem_crua",
                "Imagem bruta do detector (FOR PROCESSING); o modelo foi treinado com imagens "
                "para apresentação.",
                "fora_do_dominio",
            )
        )

    revisar_lateralidade_e_projecao(vista)
    return vista


def revisar_lateralidade_e_projecao(vista: Vista) -> None:
    """Refaz os bloqueios que dependem de lateralidade e projeção (após edição na tela)."""
    codigos = {"sem_lateralidade", "sem_projecao", "projecao_nao_validada"}
    vista.bloqueios = [b for b in vista.bloqueios if b.codigo not in codigos]
    if vista.bloqueios and vista.bloqueios[0].codigo == "nao_dicom":
        return
    if vista.lateralidade not in ("L", "R"):
        vista.bloqueios.append(
            Aviso(
                "sem_lateralidade", "Lateralidade ausente: informe se é a mama direita ou esquerda."
            )
        )
    if not vista.projecao:
        vista.bloqueios.append(Aviso("sem_projecao", "Projeção ausente: informe CC ou MLO."))
    elif vista.projecao not in PROJECOES_VALIDADAS:
        vista.bloqueios.append(
            Aviso(
                "projecao_nao_validada",
                f"Projeção {vista.projecao}: o modelo foi validado só em CC e MLO.",
                "fora_do_dominio",
            )
        )
