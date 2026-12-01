# Red de sensores para detección temprana de incendios en Viña del Mar

Proyecto 3 del ramo TEL343 Planificación y Dimensionamiento de Redes de Computadores (UTFSM).

Integrantes: Francisco Espinosa, Wuelmer Saldaña y Nicolás Núñez.

Planificación de una red LoRaWAN de sensores para la zona censal 05109071005 (laderas del sureste de Viña del Mar): simulación de incendios, ubicación de sensores, demanda de tráfico, ubicación de gateways con cobertura doble, costos y una simulación de eventos discretos de la red para validar el diseño.

## Notebook

`proyecto3.ipynb` corre el proyecto completo en orden y muestra los resultados de cada etapa: área de estudio, viento, simulación de incendios, ubicación de sensores, enlaces y gateways, tráfico, simulación de la red y figuras. Ya viene ejecutado, así que se puede leer en GitHub sin correrlo.

## Estructura

```
proyecto3.ipynb   notebook con todo el proyecto
codigo/           scripts en Python
datos/            datos de entrada
resultados/       resultados de cada etapa (se regeneran al correr los scripts)
figuras/          figuras del informe y la presentación
```

## Cómo correrlo

Con Python 3.11 o superior:

```
pip install -r requirements.txt
```

Se puede abrir `proyecto3.ipynb` con Jupyter, o correr los scripts desde la carpeta principal del repositorio, en este orden:

```
python3 codigo/viento.py        # climas de viento (estación Rodelillo)
python3 codigo/escenarios.py    # simulación de los 2.555 incendios
python3 codigo/optim.py         # voraz, NSGA-II, grillas uniformes y p-mediana exacta (unos minutos)
python3 codigo/optim2.py        # voraz con intercambio y NSGA-II sembrado
python3 codigo/red.py           # número de sensores, enlaces, gateways y tráfico
python3 codigo/trafico.py       # matriz de tráfico, costos y cifras
python3 codigo/sim.py           # simulación de eventos discretos de la red
python3 codigo/figuras.py       # figuras
python3 codigo/fig_sim.py       # figura de la simulación de la red
```

Las simulaciones usan semillas fijas, así que al correrlas de nuevo se obtienen las mismas cifras. Los archivos de `resultados/` ya vienen incluidos, por lo que se puede partir desde cualquier etapa.

`fuego.py` no se corre directamente: lo usa `escenarios.py`. Si se agregan `datos/dem.tif` (modelo de elevación) y `datos/worldcover.tif` (cobertura de suelo), `escenarios.py` los usa para la pendiente y las zonas sin combustible.

Se necesita PuLP 2.9; con versiones más nuevas falla la creación de variables.

## Datos

- Zonas censales, comunas y población del Censo 2017 (INE): paquete [chilemapas](https://github.com/pachamaltese/chilemapas).
- Datos horarios de estaciones de la Dirección Meteorológica de Chile, octubre de 2022 a marzo de 2023: [fire2a-lib](https://github.com/fire2a/fire2a-lib).

## Resultados principales

- 65 sensores: área quemada media de 19,6 ha al detectar y 29,7 min de detección media.
- 3 gateways LoRaWAN con LTE, con cada sensor al alcance de al menos dos.
- Costo total a cinco años: USD 14.617.
- En la simulación de la red, con las alarmas en SF9, la primera alarma llega en 0,23 s aunque falle un gateway.
