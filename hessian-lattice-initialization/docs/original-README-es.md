# Exploración de espacio de parámetros

Para reproducir los cálculos en una carpeta nueva, instale NumPy (versión usada 2.3.5 con Python 3.12.16) y ejecute en orden:

1. python exploracion.py
2. python validacion.py
3. python borde.py

No se requieren descargas de datos. Los scripts regeneran y sobrescriben los CSV del directorio actual. Con python exploracion.py --resumen se leen los resultados ya guardados del estudio principal y se recalcula resumen.csv sin entrenar. Los tiempos cambian según el equipo. Los signos de los autovectores pueden variar entre bibliotecas y cambiar la orientación de los mapas. Los resultados de muestreo aleatorio en ese plano pueden variar en consecuencia.

## Contenido

- trayectorias.csv contiene las 80 réplicas de seis métodos. step indica actualizaciones y passes añade las evaluaciones de la exploración. Las pérdidas train y test son entropías cruzadas binarias en logaritmo natural. Las exactitudes se expresan como fracciones. Los tiempos de cada ejecución se repiten en sus filas. No deben sumarse.
- resumen.csv contiene medias, desviación estándar de pérdida de prueba, diferencia emparejada de prueba frente a Adam con Xavier, límites bootstrap y victorias. Las filas con passes=300 comparan con el paso 300 de Adam. El resto compara a igual paso.
- nodos.csv incluye los 500 entrenamientos de seguimiento, con coeficientes enteros, autovalores, espaciado y pérdidas. El índice del centro es 12. Se compara el orden de pérdidas dentro de cada réplica.
- validacion.csv incluye la selección retrospectiva por validación. updates admite 300 pasos, passes descuenta el arranque. Los controles de validación y perímetros son exploratorios y posteriores al análisis inicial.
- borde.csv incluye la muestra adicional sobre ambos perímetros.
- informe.py es opcional. Recrea las figuras y el informe de esta ejecución en Windows con ReportLab 4.4.9, Arial y Cambria Math. El texto y algunas tablas se refieren a la ejecución original y no se actualizan automáticamente si se modifica el protocolo.

Semillas 0 a 79 para la inicialización, con desplazamientos 10000 para datos, 20000 para controles iniciales, 30000 para el orden de ejecución, 40000 para validación y 50000 para perímetros. Bootstrap percentil de medias de diferencias con 20000 remuestreos y semilla 847. El presupuesto cuenta el trabajo de entrenamiento y exploración, excluyendo las mediciones diagnósticas. El código verifica el gradiente por diferencias finitas y comprueba el centro y el ganador frente a la ejecución principal.
