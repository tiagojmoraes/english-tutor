# English Tutor

Base do aplicativo de inglês de Tiago: visual neon moderno, metodologia antiga de repetição espaçada e cadenciada.

## Regras do produto

- Tudo falado, nada digitado; alternativas existem, mas a resposta é falada.
- Inglês primeiro; português escondido atrás de clique, só por curiosidade.
- Tutor-médico, nunca juiz: contabilização fria por trás, estímulo na frente.
- Placar por conceito e por sentido, fechando ao longo de meses.
- Sessão prescrita de 15 a 25 minutos, com tempo e temas anunciados antes.
- Conversação natural norte-americana e IELTS formal sobre o mesmo motor.
- Gramática robusta dentro dos padrões de uso, não como lista solta de regras.
- Sem API de IA no app: semântica preparada na fábrica; pronúncia som a som e significado em modelos locais.
- Entrega factory: GitHub, atualização ao reabrir e APK pelo GitHub Actions quando mudar o nativo.

## Estado

Base Expo navegável com Session, Speak, Sounds e Your path. O botão de microfone ainda é visual nesta base; a próxima prova é o motor local de fonemas com a voz de Tiago.

## Audio core (v0.2.0)

On-device phoneme measurement, no cloud API, voice never leaves the phone.
Recognizer: ZIPA small CR-CTC (CC BY 4.0), 52 MB q4 ONNX copy from the
Pronunciada Hugging Face repo, downloaded once on first use into the app
document directory (not in git). Front end: Kaldi-style 80-bin log-mel
fbank in TypeScript, verified against the model on sherpa-onnx test wavs.
Scoring v1 is ZIPA + CTC forced alignment + GOP per sound. Honest limit:
the Pronunciada system (adapters + calibration over the same ZIPA) scores
~0.840 vs ~0.621 for ZIPA with standard GOP on their benchmark, so v1
colors are a first measurement, not a calibrated judgment; the calibration
layer comes later. Local SQLite schema is versioned with numbered
migrations (placement result + attempts in v1).
