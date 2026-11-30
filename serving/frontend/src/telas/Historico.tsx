import { useEffect, useState } from "react";
import { api, ErroApi, type ResumoAnalise } from "../api";
import { Carregando, Erro, SeloEstado } from "../componentes";
import { DECISOES, fmtData } from "../textos";

export function Historico() {
  const [lista, setLista] = useState<ResumoAnalise[] | null>(null);
  const [erro, setErro] = useState<string | null>(null);
  const [filtro, setFiltro] = useState<"todas" | "pendente">("todas");

  useEffect(() => {
    api
      .analises()
      .then(setLista)
      .catch((e) => setErro(e instanceof ErroApi ? e.message : "Erro inesperado."));
  }, []);

  if (erro) return <Erro texto={erro} />;
  if (!lista) return <Carregando texto="Carregando o histórico" />;

  const visiveis = filtro === "pendente" ? lista.filter((a) => a.revisao === "pendente") : lista;
  const pendentes = lista.filter((a) => a.revisao === "pendente").length;

  return (
    <section className="historico">
      <div className="historico-cabeca">
        <h1>Histórico</h1>
        <div className="filtro" role="group" aria-label="Filtrar análises">
          <button type="button" aria-pressed={filtro === "todas"} onClick={() => setFiltro("todas")}>
            Todas ({lista.length})
          </button>
          <button type="button" aria-pressed={filtro === "pendente"} onClick={() => setFiltro("pendente")}>
            Aguardando revisão ({pendentes})
          </button>
        </div>
      </div>

      {lista.length === 0 ? (
        <div className="vazio-grande">
          <p>Nenhuma análise feita ainda.</p>
          <a className="botao" href="#/nova">
            Fazer a primeira análise
          </a>
        </div>
      ) : (
        <table className="tabela-historico">
          <thead>
            <tr>
              <th scope="col">Data</th>
              <th scope="col">Direita</th>
              <th scope="col">Esquerda</th>
              <th scope="col">Revisão</th>
              <th scope="col">Imagens</th>
              <th scope="col">
                <span className="sr">Abrir</span>
              </th>
            </tr>
          </thead>
          <tbody>
            {visiveis.map((a) => (
              <tr key={a.id}>
                <td>{fmtData(a.criado_em)}</td>
                {(["R", "L"] as const).map((m) => (
                  <td key={m}>
                    <SeloEstado estado={a.mamas[m]} />
                    {a.decisoes[m] && <span className="historico-decisao">{DECISOES[a.decisoes[m]!].registrada}</span>}
                  </td>
                ))}
                <td>{a.revisao === "pendente" ? <strong>Pendente</strong> : "Concluída"}</td>
                <td className="num">{a.imagens}</td>
                <td>
                  <a href={`#/analise/${a.id}`}>Abrir</a>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </section>
  );
}
