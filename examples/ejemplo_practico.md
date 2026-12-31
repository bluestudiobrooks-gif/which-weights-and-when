# Ejemplo práctico: tu Mac lee un texto con tu voz

Escribes un texto y tu Mac lo dice con tu voz. La voz se crea en tu computadora y las grabaciones
no se suben a ningún sitio. Si te guía Claude Code, los textos que le escribas sí pasan por
Anthropic, la empresa que lo hace.

Hay dos caminos:

- **Rápido:** una sola grabación tuya de unos 10 segundos. Sin entrenar.
- **Completo:** entrenas una vez con varios minutos de tu voz, para que aprenda tu forma de hablar.

**Un caso real del camino completo.** Cambié el guion de un video de minuto y medio y no volví a
grabar. La Mac hizo 120 tomas del texto nuevo en 36 minutos y usé las 8 mejores, una por pasaje.
Esa voz se entrenó una sola vez: 17 minutos de grabaciones y una hora y 41 minutos de trabajo de
una Mac mini M4 de 16 GB.

## Lo más fácil: que te guíe Claude Code

Abre Claude Code en una carpeta vacía y pega esto:

> Descarga https://github.com/bluestudiobrooks-gif/which-weights-and-when y lee
> examples/ejemplo_practico.md. Guíame paso a paso: tú corres las órdenes; yo grabo y escucho.
> Empieza por decirme si mi Mac puede.

Si prefieres hacerlo a mano, sigue leyendo. Las órdenes se pegan en la aplicación Terminal.

## Qué hace falta

- Una Mac con chip de Apple (M1 o posterior) y macOS 14 o posterior.
- 16 GB de memoria para ir con holgura. Con 8 GB cabe justo, y falta probarlo en una de verdad.
- 8 GB libres en el disco. No es lo mismo que la memoria.
- Python 3.12, no otra versión. Si no lo tienes, baja el instalador para macOS de la
  [3.12.10](https://www.python.org/downloads/release/python-31210/). El botón grande de la portada
  de python.org da una más nueva, que no sirve aquí.

Esta orden lo dice todo sin instalar nada: el chip, la memoria en bytes (17179869184 son 16 GB), la
versión de macOS, el espacio libre y si tienes Python 3.12.

```bash
sysctl -n machdep.cpu.brand_string hw.memsize; sw_vers -productVersion; df -h .; python3.12 --version
```

## 1. Instala y mira si tu Mac puede

Baja unos 400 MB. El modelo todavía no. Si la Mac pide instalar las herramientas de desarrollo,
acepta y repite la orden.

```bash
git clone https://github.com/bluestudiobrooks-gif/which-weights-and-when
cd which-weights-and-when
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m lowmem_lora.fits
```

La última orden tarda unos segundos. Busca una de estas frases:

- «It fits»: cabe. Sigue.
- «It fits with little to spare»: cabe justo. Cierra los demás programas antes de cada paso.
- «It does not fit»: no cabe. No sigas.

Cada vez que abras Terminal de nuevo, entra en la carpeta `which-weights-and-when` y repite
`source .venv/bin/activate`. Sin eso, las órdenes no funcionan.

## 2. Prueba rápida, con una sola grabación

Baja el modelo. Son 5 GB, una sola vez:

```bash
hf download openbmb/VoxCPM2 --revision 7936080b41163874f38610f46f438e2c0757f9fd --local-dir VoxCPM2
```

Graba unos 10 segundos con Notas de Voz, que ya viene en la Mac y en el iPhone. Habla con
naturalidad, en un cuarto silencioso. Escribe `open .` para ver la carpeta en una ventana, arrastra
ahí la grabación y llámala `mi_voz.m4a`.

Ahora escribe lo que quieres oír:

```bash
python -m lowmem_lora.speak VoxCPM2 none "Hola. Este texto lo escribí, no lo grabé." tomas --reference mi_voz.m4a
```

En la carpeta `tomas` quedan cuatro versiones: `01-1.wav`, `01-2.wav`… Cada una suena un poco
distinta. En una Mac mini M4 tardó menos de un minuto y ocupó 3,7 GB de memoria. Si alguna te
basta, ya terminaste.

## 3. Entrena con tu voz

### Graba

Una frase por grabación, de 5 a 12 segundos. Para empezar bastan 4 minutos: unas 30 frases.
Escríbelas antes y léelas en orden. Sirve Notas de Voz. Si puedes, graba en dos o tres días
distintos: con pocos minutos, el modelo aprende tanto el cuarto y el micrófono como la voz.

Esta orden crea la carpeta de las grabaciones y la abre en una ventana:

```bash
mkdir -p my_voice/clips && open my_voice/clips
```

Arrástralas ahí y nómbralas en el orden en que las leíste: `000.m4a`, `001.m4a`, `002.m4a`…
Claude Code puede hacerlo por ti.

### Haz la lista

El programa necesita saber qué dices en cada grabación. Es un archivo, `my_voice/manifest.jsonl`,
con una línea por grabación. No lo escribas a mano: dale a Claude Code las frases que leíste, en
orden, y pídele que lo haga. Queda así:

```json
{"id": 0, "audio": "clips/000.m4a", "text": "Lo que dije en la primera grabación.", "session": "casa"}
{"id": 1, "audio": "clips/001.m4a", "text": "Lo que dije en la segunda.", "session": "casa"}
{"id": 2, "audio": "clips/002.m4a", "text": "Esta la aparto para medir el avance.", "session": "casa", "held_out": true}
```

- `id` es un número distinto para cada una.
- `session` es el lugar o el día en que grabaste.
- `held_out` aparta una grabación: el programa no aprende de ella y la usa para medir si mejora.
  Aparta tres o cuatro.

Antes de seguir, escucha cuatro o cinco grabaciones y comprueba que dicen lo que pone su línea. Si
el orden se cruzó, el programa aprende mal y no puede avisarte.

### Entrena

La primera orden prepara las grabaciones. La segunda entrena: en una Mac mini M4 tardó unos 26
minutos. `caffeinate -i` evita que la Mac se duerma mientras tanto. Déjala enchufada y abierta.

```bash
python -m lowmem_lora.frontend VoxCPM2 my_voice/manifest.jsonl my_voice/cache.pt
caffeinate -i python -m lowmem_lora.train VoxCPM2 my_voice/cache.pt runs/first
```

Verás líneas con números: es normal. Si tu Mac va justa, prueba antes con `--stop-after 5` al
final de la segunda orden: son cinco pasos y termina en un par de minutos. Si va bien, repite la
orden sin eso, porque con cinco pasos todavía no aprendió.

### Escribe y escucha

Guarda tu texto en `texto.txt`, dentro de la misma carpeta, con un pasaje de una a tres frases en
cada línea. En TextEdit, elige antes Formato > Convertir en texto normal.

```bash
python -m lowmem_lora.speak VoxCPM2 runs/first texto.txt narracion --takes 8
```

Escucha las ocho versiones de cada pasaje y quédate con la mejor. Si ninguna te gusta, repite la
orden: salen otras distintas y se añaden a las que ya tenías. Si cambias el texto, usa otra
carpeta, por ejemplo `narracion2`, para no mezclarlas.

## Cuando ya te funcione

**Más grabaciones y más tiempo.** Yo usé 17 minutos de voz y esta versión. Tardó una hora y 41
minutos, y el programa llegó a ocupar casi 7 GB de memoria en total, así que es para 16 GB o más.
Añade las grabaciones nuevas a la lista y corre las dos órdenes: sin la primera, entrenaría solo
con las de antes. Después usa `runs/long` donde decía `runs/first`.

```bash
python -m lowmem_lora.frontend VoxCPM2 my_voice/manifest.jsonl my_voice/cache.pt
caffeinate -i python -m lowmem_lora.train VoxCPM2 my_voice/cache.pt runs/long --steps 480 --accumulate 4
```

**Que tome el ritmo de una grabación tuya.** Dale una y las palabras exactas que dices en ella:

```bash
python -m lowmem_lora.speak VoxCPM2 runs/first texto.txt narracion --after my_voice/clips/000.m4a --after-text "Lo que dije en la primera grabación."
```

## Si algo falla

- **Dice «out of memory».** Faltó memoria. Cierra los demás programas y repite. Si vuelve a pasar,
  añade al final de la misma orden `--together 1` si estaba hablando, o
  `--train residual_lm,feat_decoder` si estaba entrenando. No pongas el límite en 0.0, aunque el
  mensaje lo sugiera: la Mac se puede bloquear.
- **Dice «No module named» o «command not found: python».** Entra en la carpeta
  `which-weights-and-when` y repite `source .venv/bin/activate`.
- **Dice «the model is not here».** Falta el modelo o su descarga se cortó. Repite la orden que lo baja.
- **Dice «there is no such file» o «cannot be read».** El nombre no coincide con el del archivo, o
  la grabación está en otro formato. Expórtala como `.m4a` o `.wav`.
- **Dice «it lasts…».** La grabación pasa de 30 segundos. Córtala.
- **Una toma se corta o se alarga.** Descártala y repite la orden para tener otras.
- **Dice mal una palabra.** Escríbela como suena: «dos veintidós» en lugar de «2:22».

## Qué esperar

No esperes una copia perfecta. En una prueba a ciegas con mi primer entrenamiento, de 4 minutos de
voz, distinguí mi voz real las cuatro veces. Ese entrenamiento bajó el error con frases nuevas
grabadas los mismos días, pero lo subió un poco con las de otro día. Con 17 minutos y grabaciones de
todos los días, bajó en todas. El timbre casi no cambió: VoxCPM2 ya lo imita bastante bien con una
sola grabación. Prueba los dos caminos y compara.

Nadie ha contado todavía una prueba en una Mac de 8 GB: aquí solo se imitaron sus límites en una
de 16. Si lo intentas, cuéntalo en [Issues](https://github.com/bluestudiobrooks-gif/which-weights-and-when/issues).

## Úsalo bien

Solo con tu voz, o con la de alguien que te haya dado permiso, y di que el resultado está hecho
con IA. Los autores de VoxCPM2, OpenBMB, prohíben usarlo para suplantar, engañar o desinformar.
