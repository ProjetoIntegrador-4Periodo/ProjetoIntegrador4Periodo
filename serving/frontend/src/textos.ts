import type { Decisao, EstadoMama, Mama } from "./api";

// Cada estado tem nome, frase e forma próprios: a cor nunca é a única pista (RNF-24).
export const ESTADOS: Record<EstadoMama, { curto: string; frase: string }> = {
  suspeita: {
    curto: "Suspeita",
    frase: "Escore acima do limiar de seleção. A IA sugere atenção a esta mama.",
  },
  revisar: {
    curto: "Atenção",
    frase: "Escore entre o limiar de alta sensibilidade e o de seleção. Revisão atenta sugerida.",
  },
  baixa: {
    curto: "Sem achado",
    frase: "Escore abaixo do limiar de alta sensibilidade. A IA não sugere achado.",
  },
  inconclusiva: {
    curto: "Inconclusiva",
    frase: "A análise não é confiável para esta mama. Leia pelo fluxo convencional.",
  },
  sem_imagens: {
    curto: "Sem imagens",
    frase: "Nenhuma imagem desta mama foi enviada.",
  },
};

export const MAMA: Record<Mama, string> = { R: "Mama direita", L: "Mama esquerda" };
export const MAMA_CURTA: Record<Mama, string> = { R: "Direita", L: "Esquerda" };

export const DECISOES: Record<Decisao, { rotulo: string; registrada: string }> = {
  confirmada: { rotulo: "Concordo com a sugestão", registrada: "Concordou com a sugestão" },
  rejeitada: { rotulo: "Discordo da sugestão", registrada: "Discordou da sugestão" },
  inconclusiva: { rotulo: "Inconclusivo", registrada: "Considerou inconclusivo" },
};

const numero = new Intl.NumberFormat("pt-BR", { minimumFractionDigits: 3, maximumFractionDigits: 3 });
const percentual = new Intl.NumberFormat("pt-BR", { style: "percent", maximumFractionDigits: 0 });
const dataHora = new Intl.DateTimeFormat("pt-BR", { dateStyle: "short", timeStyle: "short" });

export const fmtEscore = (x: number) => numero.format(x);
export const fmtPct = (x: number) => percentual.format(x);
const probabilidade = new Intl.NumberFormat("pt-BR", { style: "percent", minimumFractionDigits: 1, maximumFractionDigits: 1 });
export const fmtProb = (x: number) => probabilidade.format(x);
export const fmtData = (iso: string) => dataHora.format(new Date(iso));
export const fmtMB = (bytes: number) => `${(bytes / 1024 / 1024).toLocaleString("pt-BR", { maximumFractionDigits: 1 })} MB`;
