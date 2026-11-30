import { useRef, useState } from "react";
import { irPara } from "../App";
import { api, ErroApi, type Exame, type Mama, type Vista } from "../api";
import { Erro, ListaAvisos } from "../componentes";
import { MAMA_CURTA, fmtMB } from "../textos";

type Envio = { nome: string; estado: "enviando" | "erro"; erro?: string };

export function NovaAnalise() {
  const [exame, setExame] = useState<Exame | null>(null);
  const [envios, setEnvios] = useState<Envio[]>([]);
  const [arrastando, setArrastando] = useState(false);
  const [analisando, setAnalisando] = useState(false);
  const [erro, setErro] = useState<string | null>(null);
  const entrada = useRef<HTMLInputElement>(null);
  const exameAtual = useRef<Exame | null>(null);

  const mensagem = (e: unknown) => (e instanceof ErroApi ? e.message : "Erro inesperado.");

  async function garantirExame(): Promise<Exame> {
    if (exameAtual.current) return exameAtual.current;
    const novo = await api.criarExame();
    exameAtual.current = novo;
    setExame(novo);
    return novo;
  }

  async function enviar(arquivos: FileList | File[]) {
    setErro(null);
    const lista = Array.from(arquivos);
    if (!lista.length) return;
    let alvo: Exame;
    try {
      alvo = await garantirExame();
    } catch (e) {
      setErro(mensagem(e));
      return;
    }
    setEnvios((atual) => [...atual, ...lista.map((a) => ({ nome: a.name, estado: "enviando" as const }))]);
    for (const arquivo of lista) {
      try {
        const atualizado = await api.enviarArquivo(alvo.id, arquivo);
        exameAtual.current = atualizado;
        setExame(atualizado);
        setEnvios((atual) => atual.filter((e) => e.nome !== arquivo.name));
      } catch (e) {
        setEnvios((atual) =>
          atual.map((x) => (x.nome === arquivo.name ? { ...x, estado: "erro", erro: mensagem(e) } : x)),
        );
      }
    }
  }

  async function corrigir(vista: Vista, dados: { lateralidade?: Mama; projecao?: string }) {
    if (!exame) return;
    try {
      const atualizado = await api.corrigirVista(exame.id, vista.id, dados);
      exameAtual.current = atualizado;
      setExame(atualizado);
    } catch (e) {
      setErro(mensagem(e));
    }
  }

  async function remover(vista: Vista) {
    if (!exame) return;
    try {
      const atualizado = await api.removerVista(exame.id, vista.id);
      exameAtual.current = atualizado;
      setExame(atualizado);
    } catch (e) {
      setErro(mensagem(e));
    }
  }

  async function analisar() {
    if (!exame) return;
    setAnalisando(true);
    setErro(null);
    try {
      const analise = await api.analisar(exame.id);
      irPara(`/analise/${analise.id}`);
    } catch (e) {
      setErro(mensagem(e));
      setAnalisando(false);
    }
  }

  function recomecar() {
    exameAtual.current = null;
    setExame(null);
    setEnvios([]);
    setErro(null);
  }

  const vistas = exame?.vistas ?? [];
  const analisaveis = vistas.filter((v) => v.analisavel).length;
  const enviando = envios.some((e) => e.estado === "enviando");

  return (
    <section className="nova">
      <div className="nova-cabeca">
        <h1>Nova análise</h1>
        <p className="lede">
          Envie as imagens DICOM de um exame de mamografia 2D. Confira mama e projeção de cada arquivo antes de
          analisar: a IA avalia cada mama separadamente.
        </p>
      </div>

      <div
        className={`soltar${arrastando ? " soltar-ativo" : ""}`}
        onDragOver={(e) => {
          e.preventDefault();
          setArrastando(true);
        }}
        onDragLeave={() => setArrastando(false)}
        onDrop={(e) => {
          e.preventDefault();
          setArrastando(false);
          enviar(e.dataTransfer.files);
        }}
      >
        <p>Arraste os arquivos do exame para cá</p>
        <button type="button" className="botao botao-secundario" onClick={() => entrada.current?.click()}>
          Escolher arquivos
        </button>
        <input
          ref={entrada}
          type="file"
          multiple
          accept=".dcm,application/dicom,*/*"
          hidden
          onChange={(e) => {
            if (e.target.files) enviar(e.target.files);
            e.target.value = "";
          }}
        />
        <p className="soltar-nota">Arquivos .dcm, um por imagem. Nenhum pixel é gravado em disco pelo serviço.</p>
      </div>

      {exame && (
        <div className="grade-vistas" aria-label="Vistas esperadas">
          {exame.vistas_esperadas.map((v) => (
            <div key={`${v.mama}-${v.projecao}`} className={`vista-esperada${v.quantidade ? " presente" : ""}`}>
              <span className="vista-esperada-nome">
                {v.mama}-{v.projecao}
              </span>
              <span className="vista-esperada-estado">
                {v.quantidade === 0 ? "Ausente" : v.quantidade === 1 ? "Pronta" : `${v.quantidade} imagens`}
              </span>
            </div>
          ))}
        </div>
      )}

      {(vistas.length > 0 || envios.length > 0) && (
        <table className="tabela-vistas">
          <thead>
            <tr>
              <th scope="col">Arquivo</th>
              <th scope="col">Mama</th>
              <th scope="col">Projeção</th>
              <th scope="col">Situação</th>
              <th scope="col">
                <span className="sr">Ações</span>
              </th>
            </tr>
          </thead>
          <tbody>
            {vistas.map((v) => (
              <tr key={v.id} className={v.analisavel ? "" : "linha-bloqueada"}>
                <td>
                  <span className="arquivo-nome">{v.arquivo}</span>
                  <span className="arquivo-meta">
                    {fmtMB(v.tamanho_bytes)}
                    {v.modalidade && `, ${v.modalidade}`}
                    {v.linhas && v.colunas && `, ${v.colunas} x ${v.linhas}`}
                  </span>
                </td>
                <td>
                  <select
                    aria-label={`Mama de ${v.arquivo}`}
                    value={v.lateralidade ?? ""}
                    onChange={(e) => corrigir(v, { lateralidade: e.target.value as Mama })}
                    disabled={v.bloqueios.some((b) => b.codigo === "nao_dicom")}
                  >
                    <option value="" disabled>
                      Informe
                    </option>
                    <option value="R">{MAMA_CURTA.R}</option>
                    <option value="L">{MAMA_CURTA.L}</option>
                  </select>
                  <Origem origem={v.origem_lateralidade} />
                </td>
                <td>
                  <select
                    aria-label={`Projeção de ${v.arquivo}`}
                    value={v.projecao && ["CC", "MLO"].includes(v.projecao) ? v.projecao : v.projecao ? "outra" : ""}
                    onChange={(e) => corrigir(v, { projecao: e.target.value })}
                    disabled={v.bloqueios.some((b) => b.codigo === "nao_dicom")}
                  >
                    <option value="" disabled>
                      Informe
                    </option>
                    <option value="CC">CC</option>
                    <option value="MLO">MLO</option>
                    {v.projecao && !["CC", "MLO"].includes(v.projecao) && (
                      <option value="outra" disabled>
                        {v.projecao}
                      </option>
                    )}
                  </select>
                  <Origem origem={v.origem_projecao} />
                </td>
                <td className="situacao">
                  {v.analisavel ? <span className="situacao-ok">Pronta para análise</span> : null}
                  <ListaAvisos avisos={[...v.bloqueios, ...v.avisos]} compacta />
                </td>
                <td>
                  <button type="button" className="botao-texto" onClick={() => remover(v)}>
                    Remover
                  </button>
                </td>
              </tr>
            ))}
            {envios.map((e) => (
              <tr key={`envio-${e.nome}`} className={e.estado === "erro" ? "linha-bloqueada" : "linha-enviando"}>
                <td>
                  <span className="arquivo-nome">{e.nome}</span>
                </td>
                <td colSpan={4}>{e.estado === "enviando" ? "Enviando e lendo o cabeçalho" : e.erro}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}

      {exame && <ListaAvisos avisos={exame.problemas} />}
      {erro && <Erro texto={erro} />}

      {exame && (
        <div className="nova-acoes">
          <button
            type="button"
            className="botao"
            disabled={!exame.pode_analisar || analisando || enviando}
            onClick={analisar}
          >
            {analisando ? "Analisando" : `Analisar ${analisaveis} ${analisaveis === 1 ? "imagem" : "imagens"}`}
          </button>
          <button type="button" className="botao-texto" onClick={recomecar} disabled={analisando}>
            Descartar e recomeçar
          </button>
          <p className="nova-acoes-nota" role="status">
            {analisando
              ? "Pré-processando e analisando na CPU. Leva alguns segundos por imagem."
              : !exame.pode_analisar && vistas.length
                ? "Resolva as pendências acima para liberar a análise."
                : "Imagens com pendência ficam fora da análise; as demais seguem."}
          </p>
        </div>
      )}
    </section>
  );
}

function Origem({ origem }: { origem: "dicom" | "usuario" | null }) {
  if (!origem) return null;
  return <span className="origem">{origem === "dicom" ? "do DICOM" : "informado"}</span>;
}
