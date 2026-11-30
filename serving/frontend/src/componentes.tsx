import type { Aviso, EstadoMama, ResultadoMama } from "./api";
import { ESTADOS, fmtEscore } from "./textos";

// Forma por estado, além da cor: triângulo, losango, círculo, quadrado tracejado.
export function FormaEstado({ estado }: { estado: EstadoMama }) {
  const comum = { width: 12, height: 12, viewBox: "0 0 12 12", "aria-hidden": true } as const;
  switch (estado) {
    case "suspeita":
      return (
        <svg {...comum}>
          <path d="M6 1 L11 10.5 L1 10.5 Z" fill="currentColor" />
        </svg>
      );
    case "revisar":
      return (
        <svg {...comum}>
          <path d="M6 0.8 L11.2 6 L6 11.2 L0.8 6 Z" fill="currentColor" />
        </svg>
      );
    case "baixa":
      return (
        <svg {...comum}>
          <circle cx="6" cy="6" r="4.6" fill="currentColor" />
        </svg>
      );
    default:
      return (
        <svg {...comum}>
          <rect x="1.5" y="1.5" width="9" height="9" fill="none" stroke="currentColor" strokeWidth="1.6" strokeDasharray="2.2 1.6" />
        </svg>
      );
  }
}

export function SeloEstado({ estado, grande = false }: { estado: EstadoMama; grande?: boolean }) {
  return (
    <span className={`selo selo-${estado}${grande ? " selo-grande" : ""}`}>
      <FormaEstado estado={estado} />
      {ESTADOS[estado].curto}
    </span>
  );
}

const ROTULO_SEVERIDADE = { fora_do_dominio: "Fora do domínio validado", atencao: "Atenção", info: "Informação" };

export function ListaAvisos({ avisos, compacta = false }: { avisos: Aviso[]; compacta?: boolean }) {
  if (!avisos.length) return null;
  return (
    <ul className={`avisos${compacta ? " avisos-compacta" : ""}`}>
      {avisos.map((a, i) => (
        <li key={`${a.codigo}-${i}`} className={`aviso aviso-${a.severidade}`}>
          <span className="aviso-tipo">{ROTULO_SEVERIDADE[a.severidade]}</span>
          <span>{a.mensagem}</span>
        </li>
      ))}
    </ul>
  );
}

// Escala por raiz quadrada: os limiares 0,03 e 0,39 ficam legíveis na mesma régua.
const posicao = (x: number) => `${(Math.sqrt(Math.min(Math.max(x, 0), 1)) * 100).toFixed(2)}%`;

export function Regua({
  mama,
  limiares,
  apagada = false,
}: {
  mama: ResultadoMama;
  limiares: { sens90: number; selecao: number };
  apagada?: boolean;
}) {
  if (mama.escore === null) return null;
  const { sens90, selecao } = limiares;
  return (
    <figure className={`regua${apagada ? " regua-apagada" : ""}`}>
      <div
        className="regua-trilho"
        role="img"
        aria-label={`Escore ${fmtEscore(mama.escore)}. Limiar de alta sensibilidade ${fmtEscore(sens90)}, limiar de seleção ${fmtEscore(selecao)}.`}
      >
        <span className="regua-zona zona-baixa" style={{ left: 0, width: posicao(sens90) }} />
        <span
          className="regua-zona zona-revisar"
          style={{ left: posicao(sens90), width: `calc(${posicao(selecao)} - ${posicao(sens90)})` }}
        />
        <span className="regua-zona zona-suspeita" style={{ left: posicao(selecao), right: 0 }} />
        <span className="regua-limiar" style={{ left: posicao(sens90) }} />
        <span className="regua-limiar" style={{ left: posicao(selecao) }} />
        {mama.intervalo && (
          <span
            className="regua-intervalo"
            style={{
              left: posicao(mama.intervalo[0]),
              width: `calc(${posicao(mama.intervalo[1])} - ${posicao(mama.intervalo[0])})`,
            }}
          />
        )}
        <span className="regua-marca" style={{ left: posicao(mama.escore) }} />
      </div>
      <div className="regua-eixo" aria-hidden="true">
        <span style={{ left: 0 }}>0</span>
        <span style={{ left: posicao(sens90) }}>
          {fmtEscore(sens90)}
          <small>sensib. 90%</small>
        </span>
        <span style={{ left: posicao(selecao) }}>
          {fmtEscore(selecao)}
          <small>seleção F2</small>
        </span>
        <span style={{ left: "100%" }}>1</span>
      </div>
    </figure>
  );
}

export function Carregando({ texto }: { texto: string }) {
  return (
    <p className="carregando" role="status">
      {texto}
    </p>
  );
}

export function Erro({ texto, acao }: { texto: string; acao?: React.ReactNode }) {
  return (
    <div className="erro" role="alert">
      <p>{texto}</p>
      {acao}
    </div>
  );
}
