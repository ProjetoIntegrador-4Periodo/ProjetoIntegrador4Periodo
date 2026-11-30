import { useEffect, useState } from "react";
import { api, type Saude } from "./api";
import { Historico } from "./telas/Historico";
import { Modelo } from "./telas/Modelo";
import { NovaAnalise } from "./telas/NovaAnalise";
import { Resultado } from "./telas/Resultado";

type Rota = { tela: "nova" } | { tela: "historico" } | { tela: "modelo" } | { tela: "analise"; id: string };

function lerRota(): Rota {
  const partes = window.location.hash.replace(/^#\/?/, "").split("/");
  if (partes[0] === "analise" && partes[1]) return { tela: "analise", id: partes[1] };
  if (partes[0] === "historico") return { tela: "historico" };
  if (partes[0] === "modelo") return { tela: "modelo" };
  return { tela: "nova" };
}

export const irPara = (caminho: string) => {
  window.location.hash = caminho;
};

export function App() {
  const [rota, setRota] = useState<Rota>(lerRota);
  const [saude, setSaude] = useState<Saude | null>(null);
  const [semApi, setSemApi] = useState(false);

  useEffect(() => {
    const aoMudar = () => {
      setRota(lerRota());
      window.scrollTo(0, 0);
    };
    window.addEventListener("hashchange", aoMudar);
    return () => window.removeEventListener("hashchange", aoMudar);
  }, []);

  useEffect(() => {
    let ativo = true;
    const consultar = () =>
      api
        .saude()
        .then((s) => ativo && (setSaude(s), setSemApi(false)))
        .catch(() => ativo && setSemApi(true));
    consultar();
    const intervalo = window.setInterval(consultar, 15000);
    return () => {
      ativo = false;
      window.clearInterval(intervalo);
    };
  }, []);

  const aba = (destino: Rota["tela"], rotulo: string, href: string) => (
    <a href={href} className="aba" aria-current={rota.tela === destino ? "page" : undefined}>
      {rotulo}
    </a>
  );

  return (
    <>
      <header className="topo">
        <div className="topo-marca">
          <span className="topo-nome">Leitura assistida de mamografia</span>
          <span className="topo-servico">
            {semApi ? (
              <span className="sinal sinal-erro">Serviço de análise fora do ar</span>
            ) : saude?.pronto ? (
              <span className="sinal">
                Modelo {saude.modelo} na {saude.dispositivo?.toUpperCase()}
              </span>
            ) : (
              <span className="sinal sinal-espera">Carregando o modelo</span>
            )}
          </span>
        </div>
        <nav className="abas" aria-label="Seções">
          {aba("nova", "Nova análise", "#/nova")}
          {aba("historico", "Histórico", "#/historico")}
          {aba("modelo", "Sobre o modelo", "#/modelo")}
        </nav>
        <p className="selo-sugestao" role="note">
          Sugestão de apoio. Não é laudo e depende de revisão médica.
        </p>
      </header>
      <main className="conteudo">
        {rota.tela === "nova" && <NovaAnalise />}
        {rota.tela === "historico" && <Historico />}
        {rota.tela === "modelo" && <Modelo />}
        {rota.tela === "analise" && <Resultado key={rota.id} id={rota.id} />}
      </main>
    </>
  );
}
