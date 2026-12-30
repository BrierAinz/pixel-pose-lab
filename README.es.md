<picture>
  <source media="(prefers-color-scheme: light)" srcset="assets/hero-dia.svg">
  <img src="assets/hero-noche.svg" width="100%" alt="Pixel Pose Lab · Mano que sujeta un lápiz">
</picture>

# Pixel Pose Lab

[English](README.md)

**Dibuja una mano que de verdad sujete el objeto.**

¿Dibujas pixel art o generas sprites con código? Compara cada agarre desde dos ángulos. En el ejemplo central, al pulgar le falta [un 11,8 % del ancho de la palma](examples/cylinder.txt) para tocar el cilindro.

<picture>
  <source media="(prefers-color-scheme: light)" srcset="assets/demo-dia.svg">
  <img src="assets/demo-noche.svg" width="100%" alt="Generar una pose, ubicar la mano y medir el contacto">
</picture>

![Tres agarres de cilindro desde dos ángulos](examples/cylinder.png)

## ¿Para qué sirve?

El pulgar puede apoyarse en otro dedo y dar la impresión de que la mano está cerrada. Compara el agarre central con el del cilindro más grueso. Cuando la distancia pasa de positiva a negativa, el pulgar ya atraviesa la superficie.

## Primeros pasos

Desde la raíz del proyecto, crea y activa un entorno local con Python 3.11.

**Windows (PowerShell)**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS (bash, zsh)**

```sh
python3.11 -m venv .venv
source .venv/bin/activate
```

En la misma terminal, ejecuta

```sh
python -m pip install -r requirements.txt
python gallery.py --output sheet.png
python gallery.py --shape sphere --output ball.png
```

Cada orden genera una hoja con tres radios vistos a 0° y 55°. La CPU busca una pose del pulgar por radio. Deja tiempo para calcular los seis agarres.

![Dos vistas de tres tamaños de esfera](examples/sphere.png)

<picture>
  <source media="(prefers-color-scheme: light)" srcset="assets/divider-dia.svg">
  <img src="assets/divider-noche.svg" width="100%" alt="">
</picture>

## Cómo funciona

<picture>
  <source media="(prefers-color-scheme: light)" srcset="assets/flow-dia.svg">
  <img src="assets/flow-noche.svg" width="100%" alt="Generar una pose, ubicar la mano y medir el contacto">
</picture>

El algoritmo flexiona los segmentos contra un campo de distancia con signo. Un valor negativo indica penetración y uno positivo indica hueco. Los radios se expresan en anchos de palma y las distancias en porcentaje de ese ancho. Usa `python hand.py guide.png --radius 0.15` para obtener partes, tonos, profundidad, líneas y medidas por segmento. Con `python draw.py grip.png --shape sphere --radius 0.40` obtienes un estudio en color.

## Límites y pruebas

La prueba del cilindro exige entre −3 % y +0,5 % para cuatro dedos. El apoyo del pulgar en los dedos se comprueba aparte. Con la esfera de radio 0,30 el pulgar queda a +12,2 %. Consulta [las medidas](examples/sphere.txt). El muestreo estima geometría y no demuestra fuerza ni precisión anatómica. `body.py` y `poses.py` escriben nombres fijos junto a los scripts. Ejecútalos en una copia desechable.

```sh
python -B -m unittest -v
```

## Próximos pasos

Gira la vista con `python draw.py angle.png --yaw 35` y comprueba el índice y el pulgar a tamaño final.

## Licencia

[MIT](LICENSE) · BrierStudios · [Contribuir](CONTRIBUTING.md) · [Seguridad](SECURITY.md)
