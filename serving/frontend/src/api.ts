// Tipos e chamadas da API do serving (serving/api/app.py).

export type Mama = "R" | "L";
export type Severidade = "info" | "atencao" | "fora_do_dominio";
export type EstadoMama = "suspeita" | "revisar" | "baixa" | "inconclusiva" | "sem_imagens";
export type Decisao = "confirmada" | "rejeitada" | "inconclusiva";

export interface Aviso {
  codigo: string;
  mensagem: string;
  severidade: Severidade;
}

export interface Vista {
  id: string;
  arquivo: string;
  tamanho_bytes: number;
  sha256: string;
  lateralidade: Mama | null;
  projecao: string | null;
  origem_lateralidade: "dicom" | "usuario" | null;
  origem_projecao: "dicom" | "usuario" | null;
  modalidade: string | null;
  fabricante: string | null;
  linhas: number | null;
  colunas: number | null;
  bloqueios: Aviso[];
  avisos: Aviso[];
  analisavel: boolean;
}

export interface Exame {
  id: string;
  criado_em: string;
  analise_id: string | null;
  vistas: Vista[];
  problemas: Aviso[];
  pode_analisar: boolean;
  vistas_esperadas: { mama: Mama; projecao: string; quantidade: number }[];
}

export interface VistaAnalisada extends Vista {
  analisada: boolean;
  escore: number | null;
  escore_alternativo: number | null;
  imagem_disponivel: boolean;
  etapa1: {
    espelhada: boolean;
    cobertura_mascara: number;
    spacing_estimado: boolean;
    altura_saida: number;
    largura_saida: number;
  } | null;
}

export interface ResultadoMama {
  mama: Mama;
  estado: EstadoMama;
  faixa: "suspeita" | "revisar" | "baixa" | null;
  escore: number | null;
  probabilidade: number | null;
  intervalo: [number, number] | null;
  percentil_validacao: number | null;
  incerteza: "baixa" | "alta" | null;
  vista_determinante: string | null;
  vistas: string[];
  avisos: Aviso[];
}

export interface Revisao {
  mama: Mama;
  decisao: Decisao;
  comentario: string;
  revisor: string;
  quando: string;
  estado_ia: EstadoMama;
}

export interface PontoOperacao {
  sensibilidade: number;
  especificidade: number;
}

export interface Desempenho {
  roc_auc: number | null;
  pr_auc: number | null;
  n_mamas: number | null;
  n_positivas: number | null;
  pontos_de_operacao?: { sens90: PontoOperacao; selecao: PontoOperacao };
}

export interface InfoModelo {
  run: string;
  timm_nome: string;
  representacao: string;
  entrada: [number, number];
  checkpoint_sha256: string;
  checkpoint_epoca: number | null;
  commit_treino: string;
  versao_serving: string;
  limiares: { sens90: number; selecao: number };
  metrica_selecao: string;
  calibracao: Calibracao | null;
  calibrado: boolean;
  mapa_de_calor?: boolean;
  mapa_metodo?: string | null;
  tta_flip_vertical: boolean;
  dispositivo: string;
  desempenho: { validacao: Desempenho; teste: Desempenho | null; melhor_epoca: number | null };
  dominio_validado: string;
}

export interface Calibracao {
  metodo: string;
  parametros: Record<string, number>;
  ajustada_em: string;
  n_mamas: number;
  ece_antes: number;
  ece_depois: number;
}

export interface Analise {
  id: string;
  exame_id: string;
  criado_em: string;
  duracao_s: number;
  natureza: "sugestao_de_apoio";
  modelo: InfoModelo;
  vistas: VistaAnalisada[];
  mamas: Record<Mama, ResultadoMama>;
  geral: { estado: EstadoMama };
  problemas: Aviso[];
  revisoes: Revisao[];
}

export interface ResumoAnalise {
  id: string;
  criado_em: string;
  estado_geral: EstadoMama;
  mamas: Record<Mama, EstadoMama>;
  decisoes: Partial<Record<Mama, Decisao>>;
  revisao: "pendente" | "concluida";
  modelo: string;
  imagens: number;
}

export interface Saude {
  pronto: boolean;
  modelo: string | null;
  dispositivo: string | null;
  mapa_de_calor: boolean;
}

export class ErroApi extends Error {
  constructor(
    mensagem: string,
    readonly status: number,
  ) {
    super(mensagem);
  }
}

async function pedir<T>(caminho: string, init?: RequestInit): Promise<T> {
  let resposta: Response;
  try {
    resposta = await fetch(caminho, init);
  } catch {
    throw new ErroApi("Sem conexão com o serviço de análise. Confira se a API está rodando.", 0);
  }
  if (!resposta.ok) {
    let mensagem = `Erro ${resposta.status} do serviço de análise.`;
    try {
      const corpo = await resposta.json();
      if (typeof corpo.detail === "string") mensagem = corpo.detail;
      else if (Array.isArray(corpo.detail)) mensagem = "Dados inválidos: " + corpo.detail.map((d: { msg: string }) => d.msg).join("; ");
    } catch {
      /* corpo sem JSON */
    }
    throw new ErroApi(mensagem, resposta.status);
  }
  return resposta.json() as Promise<T>;
}

const json = (corpo: unknown): RequestInit => ({
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(corpo),
});

export const api = {
  saude: () => pedir<Saude>("/api/saude"),
  modelo: () => pedir<InfoModelo>("/api/modelo"),
  criarExame: () => pedir<Exame>("/api/exames", { method: "POST" }),
  enviarArquivo: (exameId: string, arquivo: File) =>
    pedir<Exame>(`/api/exames/${exameId}/arquivos?nome=${encodeURIComponent(arquivo.name)}`, {
      method: "POST",
      headers: { "Content-Type": "application/octet-stream" },
      body: arquivo,
    }),
  corrigirVista: (exameId: string, vistaId: string, dados: { lateralidade?: Mama; projecao?: string }) =>
    pedir<Exame>(`/api/exames/${exameId}/arquivos/${vistaId}`, { method: "PATCH", ...json(dados) }),
  removerVista: (exameId: string, vistaId: string) =>
    pedir<Exame>(`/api/exames/${exameId}/arquivos/${vistaId}`, { method: "DELETE" }),
  analisar: (exameId: string) => pedir<Analise>(`/api/exames/${exameId}/analisar`, { method: "POST" }),
  analises: () => pedir<ResumoAnalise[]>("/api/analises"),
  analise: (id: string) => pedir<Analise>(`/api/analises/${id}`),
  revisar: (id: string, dados: { mama: Mama; decisao: Decisao; comentario: string; revisor: string }) =>
    pedir<Analise>(`/api/analises/${id}/revisoes`, { method: "POST", ...json(dados) }),
  urlImagem: (analiseId: string, vistaId: string) => `/api/analises/${analiseId}/imagens/${vistaId}`,
  urlMapa: (analiseId: string, vistaId: string) => `/api/analises/${analiseId}/imagens/${vistaId}/mapa`,
};
