import { useCallback, useEffect, useRef, useState } from "react";
import { api, ErroApi, type Analise, type Decisao, type Mama, type ResultadoMama, type VistaAnalisada } from "../api";
import { Carregando, Erro, ListaAvisos, Regua, SeloEstado } from "../componentes";
import { DECISOES, ESTADOS, MAMA, fmtData, fmtEscore, fmtProb } from "../textos";

type Ajustes = { brilho: number; contraste: number; invertido: boolean; mapa: boolean };
const AJUSTES_PADRAO: Ajustes = { brilho: 100, contraste: 100, invertido: false, mapa: false };

export function Resultado({ id }: { id: string }) {
  const [analise, setAnalise] = useState<Analise | null>(null);
  const [erro, setErro] = useState<string | null>(null);
  const [ajustes, setAjustes] = useState<Ajustes>(AJUSTES_PADRAO);
  const [restaurar, setRestaurar] = useState(0);
  const [ampliada, setAmpliada] = useState<string | null>(null);

  useEffect(() => {
    api
      .analise(id)
      .then(setAnalise)
      .catch((e) => setErro(e instanceof ErroApi ? e.message : "Erro inesperado."));
  }, [id]);

  if (erro) return <Erro texto={erro} acao={<a href="#/historico">Voltar ao histórico</a>} />;
  if (!analise) return <Carregando texto="Abrindo a análise" />;

  const vistaAmpliada = analise.vistas.find((v) => v.id === ampliada) ?? null;
  const foraDaAnalise = analise.vistas.filter((v) => !v.analisada);

  return (
    <section className="resultado">
      <header className="resultado-cabeca">
        <div>
          <h1>Análise de {fmtData(analise.criado_em)}</h1>
          <p className="resultado-meta">
            Exame {analise.exame_id}. {analise.vistas.filter((v) => v.analisada).length} imagens analisadas em{" "}
            {analise.duracao_s.toLocaleString("pt-BR")} s pelo modelo {analise.modelo.run}.
          </p>
        </div>
        <div className="resultado-geral">
          <span className="resultado-geral-rotulo">Resultado geral sugerido</span>
          <SeloEstado estado={analise.geral.estado} grande />
        </div>
      </header>

      {analise.modelo.calibrado ? (
        <p className="nota-calibracao">
          A probabilidade estimada vem de uma recalibração ajustada nas mamas da validação; o escore bruto superestima o
          risco. As faixas continuam definidas pelos limiares do escore.
        </p>
      ) : (
        <p className="nota-calibracao">
          O escore não é uma probabilidade de câncer: o modelo ainda não foi calibrado e tende a superestimar. Use as
          faixas, definidas pelos limiares da validação.
        </p>
      )}
      <ListaAvisos avisos={analise.problemas} />

      <div className="resultado-corpo">
        <div className="leitura">
          <BarraVisualizador
            ajustes={ajustes}
            mapaDisponivel={Boolean(analise.modelo.mapa_de_calor)}
            onAjustes={setAjustes}
            onRestaurar={() => {
              setAjustes(AJUSTES_PADRAO);
              setRestaurar((n) => n + 1);
            }}
          />

          {vistaAmpliada ? (
            <div className="ampliada">
              <button type="button" className="botao-texto" onClick={() => setAmpliada(null)}>
                Voltar às quatro vistas
              </button>
              <Imagem
                analiseId={analise.id}
                vista={vistaAmpliada}
                ajustes={ajustes}
                restaurar={restaurar}
                determinante={analise.mamas[vistaAmpliada.lateralidade as Mama]?.vista_determinante === vistaAmpliada.id}
                grande
              />
            </div>
          ) : (
            <div className="pendurar">
              {(["R", "L"] as Mama[]).map((m) => (
                <ColunaMama
                  key={m}
                  analise={analise}
                  mama={analise.mamas[m]}
                  ajustes={ajustes}
                  restaurar={restaurar}
                  onAmpliar={setAmpliada}
                />
              ))}
            </div>
          )}

          {foraDaAnalise.length > 0 && (
            <div className="fora">
              <h2>Imagens fora da análise</h2>
              <ul>
                {foraDaAnalise.map((v) => (
                  <li key={v.id}>
                    <span className="arquivo-nome">{v.arquivo}</span>
                    <ListaAvisos avisos={v.bloqueios} compacta />
                  </li>
                ))}
              </ul>
            </div>
          )}
        </div>

        <PainelRevisao analise={analise} onAtualizada={setAnalise} />
      </div>

      <footer className="resultado-rodape">
        Modelo {analise.modelo.timm_nome}, representação {analise.modelo.representacao}, checkpoint{" "}
        <code>{analise.modelo.checkpoint_sha256.slice(0, 12)}</code>, commit do treino{" "}
        <code>{analise.modelo.commit_treino.slice(0, 7)}</code>, serving {analise.modelo.versao_serving}.
      </footer>
    </section>
  );
}

function ColunaMama({
  analise,
  mama,
  ajustes,
  restaurar,
  onAmpliar,
}: {
  analise: Analise;
  mama: ResultadoMama;
  ajustes: Ajustes;
  restaurar: number;
  onAmpliar: (id: string) => void;
}) {
  const vistas = analise.vistas
    .filter((v) => v.lateralidade === mama.mama && v.analisada)
    .sort((a, b) => (a.projecao ?? "").localeCompare(b.projecao ?? ""));
  const inconclusiva = mama.estado === "inconclusiva";

  return (
    <article className={`coluna coluna-${mama.mama}`} aria-labelledby={`titulo-${mama.mama}`}>
      <div className={`veredito veredito-${mama.estado}`}>
        <div className="veredito-linha">
          <h2 id={`titulo-${mama.mama}`}>{MAMA[mama.mama]}</h2>
          <SeloEstado estado={mama.estado} grande />
        </div>
        <p className="veredito-frase">{ESTADOS[mama.estado].frase}</p>

        {mama.escore !== null && !inconclusiva && (
          <>
            <Regua mama={mama} limiares={analise.modelo.limiares} />
            <Leitura mama={mama} />
          </>
        )}
        {mama.escore !== null && inconclusiva && (
          <details className="tecnico">
            <summary>Ver o escore técnico mesmo assim</summary>
            <Regua mama={mama} limiares={analise.modelo.limiares} apagada />
            <Leitura mama={mama} />
          </details>
        )}
        <ListaAvisos avisos={mama.avisos} compacta />
      </div>

      <div className="vistas">
        {vistas.length === 0 && <p className="vazio">Sem imagens analisadas desta mama.</p>}
        {vistas.map((v) => (
          <Imagem
            key={v.id}
            analiseId={analise.id}
            vista={v}
            ajustes={ajustes}
            restaurar={restaurar}
            determinante={mama.vista_determinante === v.id && vistas.length > 1}
            onAmpliar={() => onAmpliar(v.id)}
          />
        ))}
      </div>
    </article>
  );
}

function Leitura({ mama }: { mama: ResultadoMama }) {
  if (mama.escore === null) return null;
  return (
    <dl className="leitura-dados">
      <div>
        <dt>Escore do modelo</dt>
        <dd>{fmtEscore(mama.escore)}</dd>
      </div>
      {mama.probabilidade !== null && (
        <div>
          <dt>Probabilidade estimada</dt>
          <dd>{fmtProb(mama.probabilidade)}</dd>
        </div>
      )}
      {mama.percentil_validacao !== null && (
        <div>
          <dt>Posição na validação</dt>
          <dd>maior que {mama.percentil_validacao.toLocaleString("pt-BR")}% das mamas</dd>
        </div>
      )}
      {mama.intervalo && (
        <div>
          <dt>Estabilidade</dt>
          <dd>
            {mama.incerteza === "alta" ? "Instável" : "Estável"}, de {fmtEscore(mama.intervalo[0])} a{" "}
            {fmtEscore(mama.intervalo[1])}
          </dd>
        </div>
      )}
    </dl>
  );
}

function BarraVisualizador({
  ajustes,
  mapaDisponivel,
  onAjustes,
  onRestaurar,
}: {
  ajustes: Ajustes;
  mapaDisponivel: boolean;
  onAjustes: (a: Ajustes) => void;
  onRestaurar: () => void;
}) {
  return (
    <div className="barra" role="toolbar" aria-label="Ajustes de visualização">
      <label>
        Brilho
        <input
          type="range"
          min={40}
          max={200}
          value={ajustes.brilho}
          onChange={(e) => onAjustes({ ...ajustes, brilho: Number(e.target.value) })}
        />
      </label>
      <label>
        Contraste
        <input
          type="range"
          min={40}
          max={300}
          value={ajustes.contraste}
          onChange={(e) => onAjustes({ ...ajustes, contraste: Number(e.target.value) })}
        />
      </label>
      <label className="marcar">
        <input
          type="checkbox"
          checked={ajustes.invertido}
          onChange={(e) => onAjustes({ ...ajustes, invertido: e.target.checked })}
        />
        Inverter
      </label>
      {mapaDisponivel ? (
        <label className="marcar" title="Grad-CAM: regiões que mais influenciaram o escore do modelo.">
          <input
            type="checkbox"
            checked={ajustes.mapa}
            onChange={(e) => onAjustes({ ...ajustes, mapa: e.target.checked })}
          />
          Mapa de calor
        </label>
      ) : (
        <label className="marcar marcar-desligada" title="O mapa de calor não está disponível neste serviço.">
          <input type="checkbox" disabled />
          Mapa de calor
          <span className="barra-nota">indisponível</span>
        </label>
      )}
      <button type="button" className="botao-texto" onClick={onRestaurar}>
        Restaurar visualização
      </button>
      <p className="barra-dica">Role sobre a imagem para aproximar e arraste para mover. Duplo clique amplia.</p>
      {ajustes.mapa && (
        <p className="barra-nota-mapa">
          O mapa de calor (Grad-CAM) mostra as regiões que mais influenciaram o escore do modelo. Ele não indica a
          localização de uma lesão. Cada mapa leva cerca de 1 s para ser gerado.
        </p>
      )}
    </div>
  );
}

function Imagem({
  analiseId,
  vista,
  ajustes,
  restaurar,
  determinante,
  grande = false,
  onAmpliar,
}: {
  analiseId: string;
  vista: VistaAnalisada;
  ajustes: Ajustes;
  restaurar: number;
  determinante: boolean;
  grande?: boolean;
  onAmpliar?: () => void;
}) {
  const [zoom, setZoom] = useState(1);
  const [desloc, setDesloc] = useState({ x: 0, y: 0 });
  const arrasto = useRef<{ x: number; y: number; dx: number; dy: number } | null>(null);
  const caixa = useRef<HTMLDivElement>(null);

  useEffect(() => {
    setZoom(1);
    setDesloc({ x: 0, y: 0 });
  }, [restaurar]);

  const aoRolar = useCallback((e: WheelEvent) => {
    e.preventDefault();
    setZoom((z) => Math.min(8, Math.max(1, z * (e.deltaY < 0 ? 1.15 : 1 / 1.15))));
  }, []);

  useEffect(() => {
    const el = caixa.current;
    if (!el) return;
    el.addEventListener("wheel", aoRolar, { passive: false });
    return () => el.removeEventListener("wheel", aoRolar);
  }, [aoRolar]);

  // A Etapa 1 deixa a parede torácica à esquerda. A direita é espelhada de volta para
  // as paredes se encontrarem no centro, como na leitura convencional.
  const espelhar = vista.lateralidade === "R";
  const rotulo = `${vista.lateralidade}-${vista.projecao}`;
  const filtro = `brightness(${ajustes.brilho}%) contrast(${ajustes.contraste}%)${ajustes.invertido ? " invert(1)" : ""}`;

  return (
    <figure className={`imagem${grande ? " imagem-grande" : ""}${determinante ? " imagem-determinante" : ""}`}>
      <div
        ref={caixa}
        className={`imagem-caixa imagem-caixa-${vista.lateralidade}`}
        tabIndex={0}
        aria-label={`Imagem ${rotulo}. Use as setas para mover quando aproximada.`}
        onDoubleClick={onAmpliar}
        onKeyDown={(e) => {
          const passo = 40;
          if (e.key === "+" || e.key === "=") setZoom((z) => Math.min(8, z * 1.15));
          else if (e.key === "-") setZoom((z) => Math.max(1, z / 1.15));
          else if (e.key === "ArrowLeft") setDesloc((d) => ({ ...d, x: d.x + passo }));
          else if (e.key === "ArrowRight") setDesloc((d) => ({ ...d, x: d.x - passo }));
          else if (e.key === "ArrowUp") setDesloc((d) => ({ ...d, y: d.y + passo }));
          else if (e.key === "ArrowDown") setDesloc((d) => ({ ...d, y: d.y - passo }));
          else if (e.key === "Enter" && onAmpliar) onAmpliar();
          else return;
          e.preventDefault();
        }}
        onPointerDown={(e) => {
          (e.target as HTMLElement).setPointerCapture(e.pointerId);
          arrasto.current = { x: e.clientX, y: e.clientY, dx: desloc.x, dy: desloc.y };
        }}
        onPointerMove={(e) => {
          if (!arrasto.current) return;
          setDesloc({
            x: arrasto.current.dx + e.clientX - arrasto.current.x,
            y: arrasto.current.dy + e.clientY - arrasto.current.y,
          });
        }}
        onPointerUp={() => (arrasto.current = null)}
      >
        {vista.imagem_disponivel ? (
          <div
            className="imagem-camadas"
            style={{ transform: `translate(${desloc.x}px, ${desloc.y}px) scale(${zoom}) scaleX(${espelhar ? -1 : 1})` }}
          >
            <img
              src={api.urlImagem(analiseId, vista.id)}
              alt={`Mamografia ${rotulo} pré-processada`}
              draggable={false}
              style={{ filter: filtro }}
            />
            {ajustes.mapa && (
              <img
                className="imagem-mapa"
                src={api.urlMapa(analiseId, vista.id)}
                alt={`Mapa de calor da imagem ${rotulo}`}
                draggable={false}
              />
            )}
          </div>
        ) : (
          <p className="imagem-ausente">
            Imagem não disponível. O serviço mantém só as análises recentes em memória e não grava pixels em disco.
          </p>
        )}
      </div>
      <figcaption>
        <span className="imagem-rotulo">{rotulo}</span>
        {vista.escore !== null && <span className="imagem-escore">escore {fmtEscore(vista.escore)}</span>}
        {determinante && <span className="imagem-influencia">maior escore da mama</span>}
        {zoom > 1 && <span className="imagem-zoom">{zoom.toFixed(1)}x</span>}
      </figcaption>
      {vista.avisos.length > 0 && <ListaAvisos avisos={vista.avisos} compacta />}
    </figure>
  );
}

function PainelRevisao({ analise, onAtualizada }: { analise: Analise; onAtualizada: (a: Analise) => void }) {
  const mamas = (["R", "L"] as Mama[]).filter((m) => analise.mamas[m].estado !== "sem_imagens");
  return (
    <aside className="revisao" aria-labelledby="titulo-revisao">
      <h2 id="titulo-revisao">Revisão médica</h2>
      <p className="revisao-nota">
        A decisão e o laudo são seus. Registrar aqui não gera laudo; ignorar a sugestão também é uma conduta válida.
      </p>
      {mamas.map((m) => (
        <FormRevisao key={m} analise={analise} mama={m} onAtualizada={onAtualizada} />
      ))}
    </aside>
  );
}

function FormRevisao({
  analise,
  mama,
  onAtualizada,
}: {
  analise: Analise;
  mama: Mama;
  onAtualizada: (a: Analise) => void;
}) {
  const historico = analise.revisoes.filter((r) => r.mama === mama);
  const ultima = historico[historico.length - 1];
  const [decisao, setDecisao] = useState<Decisao | null>(null);
  const [comentario, setComentario] = useState("");
  const [revisor, setRevisor] = useState(() => localStorage.getItem("revisor") ?? "");
  const [enviando, setEnviando] = useState(false);
  const [erro, setErro] = useState<string | null>(null);
  const [editando, setEditando] = useState(!ultima);

  async function registrar(e: React.FormEvent) {
    e.preventDefault();
    if (!decisao) return;
    setEnviando(true);
    setErro(null);
    try {
      localStorage.setItem("revisor", revisor.trim());
      const atualizada = await api.revisar(analise.id, { mama, decisao, comentario, revisor });
      onAtualizada(atualizada);
      setEditando(false);
      setDecisao(null);
      setComentario("");
    } catch (er) {
      setErro(er instanceof ErroApi ? er.message : "Erro inesperado.");
    } finally {
      setEnviando(false);
    }
  }

  return (
    <section className="form-revisao">
      <div className="form-revisao-cabeca">
        <h3>{MAMA[mama]}</h3>
        <SeloEstado estado={analise.mamas[mama].estado} />
      </div>

      {ultima && (
        <div className="decisao-registrada">
          <p>
            <strong>{DECISOES[ultima.decisao].registrada}</strong>, por {ultima.revisor} em {fmtData(ultima.quando)}.
          </p>
          {ultima.comentario && <p className="decisao-comentario">{ultima.comentario}</p>}
          {historico.length > 1 && (
            <p className="decisao-historico">{historico.length - 1} decisão anterior registrada para auditoria.</p>
          )}
          {!editando && (
            <button type="button" className="botao-texto" onClick={() => setEditando(true)}>
              Registrar nova decisão
            </button>
          )}
        </div>
      )}

      {editando && (
        <form onSubmit={registrar}>
          <fieldset>
            <legend className="sr">Decisão sobre a sugestão para a {MAMA[mama].toLowerCase()}</legend>
            {(Object.keys(DECISOES) as Decisao[]).map((d) => (
              <label key={d} className={`opcao${decisao === d ? " opcao-marcada" : ""}`}>
                <input
                  type="radio"
                  name={`decisao-${mama}`}
                  value={d}
                  checked={decisao === d}
                  onChange={() => setDecisao(d)}
                />
                {DECISOES[d].rotulo}
              </label>
            ))}
          </fieldset>
          <label className="campo">
            Comentário
            <textarea
              rows={3}
              maxLength={2000}
              value={comentario}
              onChange={(e) => setComentario(e.target.value)}
              placeholder={decisao === "rejeitada" ? "Explique a discordância" : "Opcional"}
            />
          </label>
          <label className="campo">
            Revisor
            <input
              type="text"
              required
              maxLength={120}
              value={revisor}
              onChange={(e) => setRevisor(e.target.value)}
              autoComplete="name"
            />
          </label>
          {erro && <Erro texto={erro} />}
          <div className="form-revisao-acoes">
            <button type="submit" className="botao" disabled={!decisao || !revisor.trim() || enviando}>
              {enviando ? "Registrando" : "Registrar decisão"}
            </button>
            {ultima && (
              <button type="button" className="botao-texto" onClick={() => setEditando(false)}>
                Cancelar
              </button>
            )}
          </div>
        </form>
      )}
    </section>
  );
}
