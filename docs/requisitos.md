# Requisitos do Sistema

Levantamento consolidado dos requisitos funcionais (RF), não funcionais (RNF) e de domínio (RD) do projeto de apoio à detecção de câncer de mama em mamografias digitais.

A planilha original com a priorização MoSCoW está em [](RF_RNF_RD.xlsx). Aqui cada requisito traz sua prioridade classificada como **Alta**, **Média** ou **Baixa**.

---

## Requisitos Funcionais (RF)

| ID | Descrição | Prioridade |
|----|-----------|------------|
| RF-01 | O sistema deve autenticar os usuários antes de permitir acesso aos exames. | Alta |
| RF-02 | O sistema deve possuir perfis diferentes para radiologista, técnico, administrador, auditor e equipe de TI. | Alta |
| RF-03 | O sistema deve permitir pesquisar pacientes e exames por identificador hospitalar, data ou número do exame. | Alta |
| RF-04 | O sistema deve importar mamografias no formato DICOM, por upload ou integração com o PACS. | Alta |
| RF-05 | O sistema deve associar corretamente as imagens ao paciente, exame, mama, lateralidade e projeção. | Alta |
| RF-06 | O sistema deve verificar a presença das vistas esperadas, como L-CC, L-MLO, R-CC e R-MLO. | Alta |
| RF-07 | O sistema deve identificar imagens ausentes, corrompidas, duplicadas ou incompatíveis. | Alta |
| RF-08 | O sistema deve exibir as mamografias em um visualizador com zoom, ajuste de contraste, inversão, navegação e comparação entre vistas. | Alta |
| RF-09 | O sistema deve executar automaticamente a análise após receber um exame válido. | Alta |
| RF-10 | O sistema deve apresentar uma estimativa de suspeita separada para a mama esquerda e para a mama direita. | Alta |
| RF-11 | O sistema deve apresentar o resultado geral do exame e informar o nível de confiança ou incerteza da análise. | Alta |
| RF-12 | O sistema deve destacar as regiões da imagem que mais influenciaram o resultado. | Alta |
| RF-13 | O sistema deve indicar quais vistas tiveram maior influência na previsão. | Média |
| RF-14 | O sistema deve avisar quando o exame estiver fora das condições para as quais o modelo foi validado. | Alta |
| RF-15 | O sistema deve permitir comparar o exame atual com exames anteriores da mesma paciente. | Média |
| RF-16 | O médico deve poder confirmar, rejeitar ou classificar como inconclusiva a sugestão da IA. | Alta |
| RF-17 | O médico deve poder registrar um comentário explicando sua decisão. | Alta |
| RF-18 | O sistema não deve emitir um laudo definitivo nem finalizar um diagnóstico sem ação explícita do médico. | Alta |
| RF-19 | O sistema deve permitir que o resultado da IA seja incorporado ao fluxo de elaboração do laudo. | Média |
| RF-20 | O sistema deve exportar o resultado para PACS, RIS, prontuário eletrônico ou sistema hospitalar. | Alta |
| RF-21 | O sistema deve manter uma fila de exames aguardando análise, processados, com erro e revisados. | Alta |
| RF-22 | O sistema pode priorizar exames potencialmente suspeitos na lista de trabalho, mantendo a ordem original visível. | Média |
| RF-23 | O sistema deve registrar todas as ações realizadas pelos usuários. | Alta |
| RF-24 | O sistema deve registrar a versão do modelo utilizada em cada análise. | Alta |
| RF-25 | O sistema deve permitir consultar novamente exatamente o resultado produzido no momento do exame. | Alta |
| RF-26 | O administrador deve poder ativar ou desativar versões do modelo. | Alta |
| RF-27 | O sistema deve fornecer painel de desempenho técnico e clínico do modelo. | Média |
| RF-28 | O sistema deve registrar falhas de importação, processamento, integração e geração de resultados. | Alta |
| RF-29 | O sistema deve permitir anonimizar ou pseudonimizar exames destinados à pesquisa. | Média |
| RF-30 | O sistema deve permitir exportar dados de auditoria e desempenho para avaliações internas autorizadas. | Média |

---

## Requisitos Não Funcionais (RNF)

| ID | Categoria | Critério | Prioridade |
|----|-----------|----------|------------|
| RNF-01 | Segurança clínica | Na ausência de imagem válida, o sistema não deve produzir uma previsão clínica. | Alta |
| RNF-02 | Supervisão humana | Toda análise deve ser marcada como sugestão de apoio e depender de revisão médica. | Alta |
| RNF-03 | Desempenho | Um exame completo deve ser analisado, preferencialmente, em até 60 segundos. | Alta |
| RNF-04 | Disponibilidade | O sistema deve atingir disponibilidade mínima de 99,5% durante o horário de operação. | Média |
| RNF-05 | Tolerância a falhas | Uma falha do modelo não deve impedir o médico de visualizar e laudar as imagens pelo fluxo convencional. | Alta |
| RNF-06 | Recuperação | Processamentos interrompidos devem poder ser retomados sem duplicar resultados. | Média |
| RNF-07 | Confidencialidade | Informações de pacientes não devem ser exibidas a usuários sem permissão. | Alta |
| RNF-08 | Criptografia | Os dados devem ser protegidos durante transmissão e armazenamento. | Alta |
| RNF-09 | Controle de acesso | O sistema deve utilizar permissões baseadas em função e, em ambiente real, autenticação multifator ou integração com identidade institucional. | Alta |
| RNF-10 | Privacidade nos logs | Logs técnicos não devem armazenar imagens, nomes ou identificadores desnecessários de pacientes. | Alta |
| RNF-11 | Auditabilidade | Toda análise deve registrar usuário, data, modelo, parâmetros, entrada, resultado e ação do médico. | Alta |
| RNF-12 | Interoperabilidade | O sistema deve suportar DICOM e integração por DICOMweb, quando disponível. | Média |
| RNF-13 | Integração clínica | Informações estruturadas devem poder ser trocadas por HL7/FHIR ou padrão adotado pelo hospital. | Baixa |
| RNF-14 | Usabilidade | O radiologista deve visualizar imagem, resultado, explicação e incerteza na mesma tela. | Média |
| RNF-15 | Consistência visual | Cores, alertas e escalas de risco devem possuir significado uniforme em todas as telas. | Média |
| RNF-16 | Escalabilidade | O sistema deve permitir aumento do número de exames sem exigir alteração completa da arquitetura. | Média |
| RNF-17 | Observabilidade | Devem existir métricas de uso de CPU, GPU, memória, filas, tempo de análise e taxa de erros. | Média |
| RNF-18 | Manutenibilidade | Componentes de importação, pré-processamento, modelo, explicação e integração devem ser independentes. | Alta |
| RNF-19 | Testabilidade | As principais funções devem possuir testes automatizados e testes de integração. | Alta |
| RNF-20 | Reprodutibilidade | Um resultado deve poder ser reproduzido usando a mesma imagem, modelo e versão de pré-processamento. | Alta |
| RNF-21 | Portabilidade | O sistema deve poder ser implantado em servidor hospitalar local ou ambiente em nuvem previamente aprovado. | Baixa |
| RNF-22 | Atualização controlada | Uma nova versão do modelo não deve substituir a anterior sem validação, aprovação e possibilidade de reversão. | Alta |
| RNF-23 | Recuperação de desastre | O sistema deve possuir política de backup e definição de tempo máximo para recuperação. | Média |
| RNF-24 | Acessibilidade | Textos e alertas não devem depender exclusivamente de cores para serem compreendidos. | Baixa |
| RNF-25 | Monitoramento de viés | O desempenho deve ser acompanhado por equipamento, instituição, faixa etária, densidade mamária e outros grupos clinicamente relevantes. | Alta |
| RNF-26 | Degradação segura | Quando houver baixa confiança, dado incompleto ou imagem fora do domínio, o sistema deve retornar “análise indisponível ou inconclusiva”, e não um resultado forçado. | Alta |

---

## Requisitos de Domínio (RD)

| ID | Regra de Domínio | Prioridade |
|----|------------------|------------|
| RD-01 | O sistema deve ser descrito como ferramenta de apoio à decisão clínica e não como substituto do radiologista. | Alta |
| RD-02 | O resultado da IA não representa, isoladamente, confirmação de câncer. | Alta |
| RD-03 | A decisão clínica final e o laudo devem permanecer sob responsabilidade do profissional habilitado. | Alta |
| RD-04 | O sistema deve reconhecer corretamente a lateralidade esquerda e direita. | Alta |
| RD-05 | O sistema deve reconhecer projeções mamográficas, especialmente CC e MLO. | Alta |
| RD-06 | Resultados devem ser apresentados por mama, porque uma paciente pode ter achados diferentes em cada lado. | Alta |
| RD-07 | O sistema deve manter o vínculo entre as diferentes vistas do mesmo exame. | Alta |
| RD-08 | Exames incompletos ou com projeções não validadas devem gerar aviso explícito. | Alta |
| RD-09 | A ferramenta deve informar para quais modalidades foi validada, como mamografia digital 2D, mamografia diagnóstica ou rastreamento. | Média |
| RD-10 | O sistema não deve analisar automaticamente tomossíntese, ultrassonografia ou ressonância caso essas modalidades não façam parte da validação. | Média |
| RD-11 | O sistema deve preservar os metadados DICOM necessários para interpretação, rastreamento e auditoria. | Alta |
| RD-12 | Marcadores, textos, bordas e artefatos da imagem não devem ser utilizados como evidência clínica pelo modelo. | Alta |
| RD-13 | O sistema deve verificar se a imagem possui qualidade mínima antes de executar a análise. | Alta |
| RD-14 | O sistema deve diferenciar resultado de classificação, localização da região suspeita e grau de incerteza. | Alta |
| RD-15 | Um mapa de calor representa influência sobre o modelo e não necessariamente a localização verdadeira de uma lesão. | Alta |
| RD-16 | A categoria BI-RADS registrada no laudo deve ser definida ou validada pelo radiologista. | Alta |
| RD-17 | Para avaliação de detecção de câncer, o padrão de referência deve utilizar confirmação clínica adequada, como patologia ou acompanhamento, conforme o protocolo do estudo. | Alta |
| RD-18 | Sensibilidade, especificidade, AUC e precisão devem ser avaliadas em pacientes que não participaram do treinamento. | Alta |
| RD-19 | O desempenho deve ser validado em dados da própria instituição antes da utilização clínica. | Média |
| RD-20 | O desempenho deve ser acompanhado separadamente por fabricante do equipamento e protocolo de aquisição. | Média |
| RD-21 | O sistema deve reconhecer casos fora da população para a qual foi validado e impedir interpretação excessivamente confiante. | Alta |
| RD-22 | Dados produzidos durante a rotina hospitalar não devem ser adicionados automaticamente ao treinamento. | Alta |
| RD-23 | Retreinamento deve ocorrer em ambiente separado, com dados autorizados, controle de versão e nova validação. | Média |
| RD-24 | Atualizações do modelo devem passar por avaliação técnica, clínica, ética e regulatória. | Média |
| RD-25 | O sistema deve permitir reconstruir qual imagem, pré-processamento e versão do modelo geraram cada resultado. | Alta |
| RD-26 | A utilização para pesquisa e a utilização clínica devem ser claramente separadas. | Baixa |
| RD-27 | Exames utilizados em pesquisa devem ser anonimizados ou pseudonimizados conforme a finalidade e a política institucional. | Baixa |
| RD-28 | O sistema deve observar o período de retenção definido pelo hospital, pela legislação e pelas políticas do prontuário. | Baixa |
| RD-29 | O sistema deve permitir que o médico ignore a sugestão da IA sem impedir a emissão do laudo. | Alta |
| RD-30 | Discordâncias entre o médico e a IA devem poder ser registradas para auditoria e melhoria posterior. | Média |
