import { useEffect, useState } from "react";
import { api, ErroApi, type Desempenho, type InfoModelo } from "../api";
import { Carregando, Erro } from "../componentes";
import { fmtEscore, fmtPct } from "../textos";

const dec = (x: number | null | undefined) =>
  x === null || x === undefined ? "sem dado" : x.toLocaleString("pt-BR", { minimumFractionDigits: 3, maximumFractionDigits: 3 });

export function Modelo() {
  const [info, setInfo] = useState<InfoModelo | null>(null);
  const [erro, setErro] = useState<string | null>(null);

  useEffect(() => {
    api
      .modelo()
      .then(setInfo)
      .catch((e) => setErro(e instanceof ErroApi ? e.message : "Erro inesperado."));
  }, []);

  if (erro) return <Erro texto={erro} />;
  if (!info) return <Carregando texto="Carregando as informações do modelo" />;

  const { validacao, teste } = info.desempenho;

  return (
    <section className="sobre">
      <h1>Sobre o modelo</h1>
      <p className="lede">
        Classificador de imagem que estima, para cada mama, o quanto as imagens se parecem com as de casos de câncer
        do conjunto de treino. É uma ferramenta de apoio à leitura, não substitui o radiologista e não localiza lesões.
      </p>

      <div className="sobre-grade">
        <section>
          <h2>Para onde ele foi validado</h2>
          <p>{info.dominio_validado}</p>
          <p>
            Fora disso, como tomossíntese, outras projeções, imagens brutas do detector ou recortes atípicos, o serviço
            marca a análise como inconclusiva em vez de mostrar um resultado.
          </p>
          {info.calibracao ? (
            <p className="nota-calibracao">
              O escore bruto superestima o risco, porque o treino viu mais casos de câncer do que a prática (1 para 10). A
              probabilidade exibida vem de uma recalibração ({info.calibracao.metodo}) ajustada em{" "}
              {info.calibracao.n_mamas.toLocaleString("pt-BR")} mamas da validação: o erro de calibração (ECE) cai de{" "}
              {fmtEscore(info.calibracao.ece_antes)} para {fmtEscore(info.calibracao.ece_depois)}. As faixas continuam
              definidas pelo escore bruto.
            </p>
          ) : (
            <p className="nota-calibracao">
              Ainda sem calibração: o escore superestima o risco e não deve ser lido como probabilidade de câncer.
            </p>
          )}
        </section>

        <section>
          <h2>Como as faixas são definidas</h2>
          <dl className="limiares">
            <div>
              <dt>Abaixo de {fmtEscore(info.limiares.sens90)}</dt>
              <dd>Sem achado sugerido. É o maior limiar que manteve sensibilidade de 90% na validação.</dd>
            </div>
            <div>
              <dt>
                De {fmtEscore(info.limiares.sens90)} a {fmtEscore(info.limiares.selecao)}
              </dt>
              <dd>Atenção. Entre o ponto de alta sensibilidade e o de seleção.</dd>
            </div>
            <div>
              <dt>A partir de {fmtEscore(info.limiares.selecao)}</dt>
              <dd>Suspeita. Limiar com o melhor F2 na validação, que pesa mais a sensibilidade que a precisão.</dd>
            </div>
          </dl>
          <p>
            A mama recebe o maior escore entre as suas imagens.
            {info.tta_flip_vertical &&
              " Cada imagem também é avaliada espelhada na vertical; se o escore mudar de faixa, o resultado é marcado como instável."}
          </p>
        </section>
      </div>

      <h2>Desempenho por mama</h2>
      <table className="tabela-desempenho">
        <thead>
          <tr>
            <th scope="col">Conjunto</th>
            <th scope="col">Mamas (positivas)</th>
            <th scope="col">ROC AUC</th>
            <th scope="col">PR AUC</th>
            <th scope="col">Sensib. / espec. em {fmtEscore(info.limiares.sens90)}</th>
            <th scope="col">Sensib. / espec. em {fmtEscore(info.limiares.selecao)}</th>
          </tr>
        </thead>
        <tbody>
          <LinhaDesempenho nome="Validação" d={validacao} />
          {teste && <LinhaDesempenho nome="Teste (hold-out, avaliado uma vez)" d={teste} />}
        </tbody>
      </table>
      <p className="nota">
        Dados do RSNA Screening Mammography, com poucos casos positivos: a precisão em uso real tende a ser baixa e
        a maioria das sugestões de suspeita serão falsos positivos. O desempenho precisa ser confirmado em dados da
        instituição antes de qualquer uso clínico.
      </p>

      <h2>Versão</h2>
      <dl className="versao">
        <div>
          <dt>Run</dt>
          <dd>{info.run}</dd>
        </div>
        <div>
          <dt>Arquitetura</dt>
          <dd>
            {info.timm_nome}, entrada {info.entrada[0]} x {info.entrada[1]}, representação {info.representacao}
          </dd>
        </div>
        <div>
          <dt>Checkpoint</dt>
          <dd>
            <code>{info.checkpoint_sha256}</code>
            {info.checkpoint_epoca !== null && `, época ${info.checkpoint_epoca}`}
          </dd>
        </div>
        <div>
          <dt>Commit do treino</dt>
          <dd>
            <code>{info.commit_treino}</code>
          </dd>
        </div>
        <div>
          <dt>Execução</dt>
          <dd>
            {info.dispositivo.toUpperCase()}, serving {info.versao_serving}
            {info.calibracao && `, calibração ${info.calibracao.metodo}`}
            {info.mapa_de_calor && `, mapa de calor por ${info.mapa_metodo ?? "Grad-CAM"}`}
          </dd>
        </div>
      </dl>
    </section>
  );
}

function LinhaDesempenho({ nome, d }: { nome: string; d: Desempenho }) {
  const ponto = (p?: { sensibilidade: number; especificidade: number }) =>
    p ? `${fmtPct(p.sensibilidade)} / ${fmtPct(p.especificidade)}` : "sem dado";
  return (
    <tr>
      <th scope="row">{nome}</th>
      <td className="num">
        {d.n_mamas?.toLocaleString("pt-BR")} ({d.n_positivas})
      </td>
      <td className="num">{dec(d.roc_auc)}</td>
      <td className="num">{dec(d.pr_auc)}</td>
      <td className="num">{ponto(d.pontos_de_operacao?.sens90)}</td>
      <td className="num">{ponto(d.pontos_de_operacao?.selecao)}</td>
    </tr>
  );
}
