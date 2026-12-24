from exploracion import *
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics as ft
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.utils import simpleSplit
for font,f in [('A','arial'),('B','arialbd')]:
    ft.registerFont(TTFont(font,'C:/Windows/Fonts/'+f+'.ttf'))
ft.registerFont(TTFont('C','C:/Windows/Fonts/cambria.ttc',subfontIndex=1))
D=Path('output/pdf')
D.mkdir(parents=True,exist_ok=True)
pdf=Canvas(str(D/'Exploracion_de_espacio_de_parametros.pdf'),pagesize=(600,820))
pdf.setTitle('Exploración de espacio de parámetros')
pdf.setAuthor('Estudio experimental')
ink='#112B40'
gray='#466075'
teal='#00766D'
red='#B44328'
blue='#285DB0'
light='#E7F3F0'
line='#CEDDE3'
def txt(x,y,s,size=10,font='A',color=ink,align='l'):
    pdf.setFillColor(HexColor(color));pdf.setFont(font,size)
    {'l':pdf.drawString,'r':pdf.drawRightString,'c':pdf.drawCentredString}[align](x,820-y,str(s))
def rect(x,y,w,h,c):
    pdf.setFillColor(HexColor(c));pdf.rect(x,820-y-h,w,h,stroke=0,fill=1)
def seg(x,y,x2,y2,c=line,w=1):
    pdf.setStrokeColor(HexColor(c));pdf.setLineWidth(w);pdf.line(x,820-y,x2,820-y2)
def dot(x,y,c,r=2):
    pdf.setFillColor(HexColor(c));pdf.circle(x,820-y,r,stroke=0,fill=1)
def par(y,s,x=40,w=520,size=11,leading=16,c=ink):
    for l in simpleSplit(s,'A',size,w):
        txt(x,y,l,size,'A',c);y+=leading
    return y
def page(n,tag,title):
    rect(40,31,18,4,teal)
    txt(66,36,'APRENDIZAJE AUTOMÁTICO     /     '+tag,9,'B',teal)
    txt(560,36,'EXPERIMENTO   01',9,'B',gray,'r')
    txt(40,80,title,25,'B')
    seg(40,777,560,777)
    txt(40,795,'Exploración de espacio de parámetros     /     Dos lunas con ruido',9,'A',gray)
    txt(560,795,f'{n}    /    4',9,'B',teal,'r')
def table(y,headers,rows,xs,h=27):
    for j,row in enumerate([headers]+rows):
        col=ink if j==0 else light if 'Malla H' in row[0] else '#F2F6F8' if j%2 else '#FFFFFF'
        rect(40,y+j*h,520,h,col)
        for k,(x,v) in enumerate(zip(xs,row)):
            txt(x,y+(j+.64)*h,v,9.6,'B' if j==0 or 'Malla H' in row[0] else 'A',
                '#FFFFFF' if not j else ink,'r' if k else 'l')
    seg(40,y+(len(rows)+1)*h,560,y+(len(rows)+1)*h)
def fmt(z,n=4): return f'{z:.{n}f}'.replace('.',',').replace('-', '−')
rows=read("trayectorias")
nodes=read("nodos")
labels=['Xavier + Adam','Malla H + Adam','Azar H + Adam','Malla Q + Adam','Mejor de 25 Xavier','Xavier + momento']
def v(m,i,k='test'):return vec(rows,m,i,k)
def avg(m,i,k='test'):return v(m,i,k).mean()
def interval(d,n=4):return '['+'  a  '.join(fmt(t,n) for t in ci(d))+']'
def timing(m):
    return np.median(v(m,0,'init_ms')+v(m,0,'train300_ms'))
page(1,'RESULTADOS','Exploración de espacio de parámetros')
par(110,'¿Ayuda a Adam elegir el punto inicial en una retícula orientada por la curvatura de la pérdida? Probamos seis estrategias con una red de 33 parámetros en 80 réplicas del problema de las dos lunas.',size=12,leading=17)
rect(40,160,520,75,light)
txt(53,182,'La malla aceleró el ajuste, pero no mejoró la predicción final',14,'B',teal)
par(203,'Tras 300 actualizaciones redujo un 25,4 % la pérdida de entrenamiento frente a Xavier + Adam. En datos nuevos la pérdida aumentó un 13,5 %, aunque la exactitud apenas cambió.',53,493,10.7,15)
txt(40,267,'Evolución de la entropía cruzada media',14,'B')
for x,c,s in [(340,teal,'Malla H + Adam'),(454,blue,'Xavier + Adam')]:
    seg(x,263,x+15,263,c,2.5);txt(x+20,267,s,9,'B',c)
def curve(x,y,key,title,lo,hi,ticks):
    txt(x,y,title,11,'B')
    X=lambda i:x+32+206*(i-50)/250
    Y=lambda z:y+145-123*(z-lo)/(hi-lo)
    for tick in ticks:
        seg(X(50),Y(tick),X(300),Y(tick),line,.6)
        txt(x+25,Y(tick)+3,fmt(tick,2),8.5,'A',gray,'r')
    for t in range(50,301,50):
        txt(X(t),y+159,t,8.5,'A',gray,'c')
    for m,c in zip(M[:2],[blue,teal]):
        vals=[(X(i),Y(avg(m,i,key))) for i in range(50,301,10)]
        for a,b in zip(vals,vals[1:]):seg(*a,*b,c,2)
        dot(*vals[-1],c,2.5)
curve(40,293,'train','Entrenamiento',.03,.30,[.05,.10,.15,.20,.25,.30])
curve(308,293,'test','Prueba',.09,.30,[.10,.15,.20,.25,.30])
txt(300,471,'Actualizaciones desde el punto elegido, sin contar la exploración inicial',9,'A',gray,'c')
txt(40,506,'Resultados tras 300 actualizaciones',14,'B')
table(522,['Método','Pérdida inicial¹','Entren.','Prueba','Exactitud²','Tiempo³'],
    [[l,fmt(avg(m,0,'train')),fmt(avg(m,T,'train')),fmt(avg(m,T)),fmt(avg(m,T,'test_acc')*100,2)+' %',fmt(timing(m),1)+' ms'] for l,m in zip(labels,M)],
    [49,248,321,388,473,550],24)
par(709,'¹ Pérdida de entrenamiento después de seleccionar el inicio.  ² Porcentaje medio de aciertos en prueba.  ³ Mediana del tiempo de selección y entrenamiento en esta ejecución, sin evaluar los conjuntos de prueba. Los tiempos dependen del equipo. Una pérdida menor indica mejores probabilidades asignadas a las clases observadas.',size=9.3,leading=13,c=gray)
pdf.showPage()
page(2,'GEOMETRÍA','Cómo se construyó la retícula')
par(110,'En cada réplica partimos de un vector de pesos Xavier con sesgos nulos. Calculamos la Hessiana de la pérdida de entrenamiento en ese centro y tomamos los dos autovectores unitarios con mayor valor absoluto del autovalor.')
rect(40,164,520,83,light)
txt(300,190,'θ(a, b) = θ₀ + a h₁ x₁ + b h₂ x₂',17,'C',teal,'c')
txt(300,214,'a, b ∈ {−2, −1, 0, 1, 2}       ·       hᵢ = c / √(|λᵢ| + 0,001)',13,'C',ink,'c')
txt(300,235,'Se fija c para que la raíz de la media de los cuadrados de los dos pasos sea 0,5.',9.5,'A',gray,'c')
par(272,'Evaluamos la pérdida en los 25 nodos y elegimos el de menor valor. Desde allí, Adam actualizó los 33 parámetros libremente. La malla se construyó una sola vez por ensayo.')
txt(40,324,'¿El mejor punto de partida conserva su ventaja?',14,'B')
par(346,'Cada celda de la derecha muestra el resultado de entrenar desde la celda correspondiente de la izquierda. El recuadro señala el mínimo de cada panel. Los colores usan escalas independientes.',size=10,leading=14,c=gray)
def heat(x,k,title):
    txt(x,393,title,11,'B')
    z=np.array([t[k] for t in nodes[:25]]).reshape(5,5)
    for i in range(5):
        txt(x+45+42*i,583,i-2,9,'A',gray,'c')
        txt(x+16,423+34*i,2-i,9,'A',gray,'r')
        for j in range(5):
            a=z[i,4-j]
            v=((a-z.min())/(z.max()-z.min()))**.65
            rgb=np.round((1-v)*np.array([0,111,103])+v*np.array([239,246,245])).astype(int)
            xx=x+24+42*i;yy=402+j*34
            rect(xx,yy,41,33,'#%02x%02x%02x'%tuple(rgb))
            txt(xx+20,yy+20,fmt(a,3),9.3,'B' if a==z.min() else 'A','#FFFFFF' if v<.43 else ink,'c')
            if a==z.min():
                pdf.setStrokeColor(HexColor('#E89532'));pdf.setLineWidth(2.5);pdf.rect(xx+1,820-yy-32,39,31,stroke=1,fill=0)
    txt(x+129,600,'Coordenada a',9,'A',gray,'c')
    txt(x-4,492,'b',9,'B',gray)
heat(40,'initial','Pérdida inicial · réplica 0')
heat(310,'train','Pérdida tras 300 pasos · réplica 0')
txt(40,632,'El inicio ganador terminó primero en 16 de 20 réplicas',13,'B',teal)
par(656,'En las primeras 20 réplicas entrenamos los 25 nodos por separado. En las cuatro restantes, el nodo elegido terminó segundo tres veces y tercero una vez. La correlación media de Spearman entre los órdenes inicial y final fue 0,926 dentro de cada malla.')
par(719,'El orden se refiere a la pérdida de entrenamiento después de 300 pasos. Estos resultados no demuestran que las trayectorias llegaran a mínimos distintos ni que se alcanzara el mínimo global.',size=10,leading=14,c=gray)
pdf.showPage()
page(3,'CONTROLES','Cuánto cuesta elegir el inicio')
par(110,'La malla H requiere 66 evaluaciones de gradiente para estimar la Hessiana mediante diferencias centrales y 25 evaluaciones de pérdida para escoger el nodo. Su preparación tomó una mediana de 14,9 ms. Con 300 actualizaciones, el tiempo total mediano fue un 27,6 % mayor que con Xavier + Adam.')
txt(40,196,'Comparación con 300 pasadas hacia adelante',14,'B')
par(218,'Se descuenta cada evaluación de entrenamiento del presupuesto, incluidas las de exploración. Esta cuenta iguala las pasadas hacia adelante. El trabajo de retropropagación y descomposición matricial varía entre métodos.',size=10,leading=14,c=gray)
table(267,['Método','Exploración','Pasos','Entren.','Prueba','Exactitud'],
    [[l,str(cost[m]),str(T-cost[m]),fmt(avg(m,T-cost[m],'train')),fmt(avg(m,T-cost[m])),fmt(avg(m,T-cost[m],'test_acc')*100,2)+' %'] for l,m in zip(labels,M)],
    [49,247,305,383,463,550],23)
par(453,'Con el presupuesto fijo, la diferencia de pérdida de prueba entre malla H y Xavier + Adam fue +0,00229 (IC del 95 % de −0,00004 a +0,00488). La diferencia de entrenamiento fue −0,00346 (de −0,00642 a +0,00019). Ambos intervalos incluyen el cero.')
txt(40,522,'¿Importa el espaciado regular o la cobertura del borde?',14,'B')
par(546,'En 76 de 80 réplicas ganó un nodo exterior. El control Azar H toma el centro y 24 puntos uniformes del rectángulo. Añadimos otro control con el centro, 8 puntos aleatorios en el perímetro del cuadrado interior y 16 en el exterior, en coordenadas (a, b).')
table(604,['Diseño en el plano H','Inicio','Entren. a 300','Prueba a 300'],
    [['Malla H', '0,4255','0,0430','0,1219'],['Azar H','0,4632','0,0472','0,1189'],['Azar en perímetros','0,4377','0,0437','0,1209']],
    [49,280,410,550],22)
par(715,'Frente al muestreo en perímetros, la diferencia de entrenamiento fue −0,00072 (IC del 95 % de −0,00163 a +0,00024). Parte de la ventaja frente al azar uniforme podría provenir de explorar el borde. Este control se añadió tras observar los resultados.',size=10,leading=14,c=gray)
pdf.showPage()
page(4,'VALIDACIÓN Y MÉTODO','Cuándo conviene detenerse')
par(111,'Al observar que la pérdida de prueba volvía a subir, añadimos un análisis exploratorio con 160 ejemplos de validación independientes por réplica. Elegimos el estado con menor pérdida de validación entre los pasos 10, 20, …, 300 y evaluamos ese estado en prueba.')
with open('validacion.csv') as file:
    val=list(csv.DictReader(file))
def pick(m,k):
    return np.array([float(row[k]) for row in val if row['method']==m and row['rule']=='updates'])
table(167,['Método','Paso mediano','Prueba','Exactitud','IC 95 % de la diferencia¹'],
    [[l,fmt(np.median(pick(m,'step')),0),fmt(pick(m,'test').mean(),5),fmt(pick(m,'test_acc').mean()*100,2)+' %',interval(pick(m,'test')-pick('Adam','test'),5) if m!='Adam' else 'Referencia'] for l,m in zip(labels,M)],
    [49,250,316,387,550],23)
par(346,'¹ Diferencia media de pérdida de prueba frente a Xavier + Adam. La selección fue retrospectiva. Se ejecutaron los 300 pasos completos, por lo que el paso elegido no representa un ahorro de tiempo medido.',size=9.7,leading=14,c=gray)
rect(40,376,520,67,light)
par(397,'Malla H y Xavier + Adam alcanzaron una pérdida de prueba cercana a 0,1044. La selección entre 25 inicios Xavier obtuvo 0,1043 con menor costo de preparación. Para esta tarea, la Hessiana no aportó una mejora clara de generalización.',53,493,10.8,15,teal)
txt(40,473,'Protocolo reproducible',14,'B')
y=496
for heading,s in [
('Datos','Dos semicírculos de radio 1 con ángulo uniforme en [0, π], centros (0, 0) y (1, 0,5), el segundo invertido. Ruido gaussiano de desviación 0,20 por coordenada. Se usaron 160 ejemplos de entrenamiento y 800 de prueba por réplica, con clases equilibradas. Se estandarizó con la media y desviación del entrenamiento.'),
('Red','Arquitectura 2–8–1 con tanh y salida logística. Xavier uniforme y sesgos nulos. Adam con tasa 0,03, β₁ = 0,9, β₂ = 0,999 y ε = 10⁻⁸. El descenso con momento usó tasa 0,05 e inercia 0,9. Ambos trabajaron con el lote completo y tasas fijas, sin ajuste exhaustivo.'),
('Controles','Malla Q usa dos vectores ortonormales aleatorios y pasos de 0,5. Mejor de 25 Xavier conserva el mejor inicio por pérdida de entrenamiento y aplica Adam. La Hessiana se estimó con incremento 0,0001.'),
('Incertidumbre','Las 80 semillas cambian los datos y el inicio, compartidos entre métodos. Los intervalos percentiles usan 20.000 remuestreos de diferencias emparejadas, sin ajuste por comparaciones múltiples. El estudio cubre una sola arquitectura y distribución sintética.')]:
    txt(40,y,heading,10,'B',teal)
    y=par(y,s.replace('β₁','β1').replace('β₂','β2').replace('10⁻⁸','1e−8'),122,438,9.7,13.4)+9
print('fin protocolo',y)
for k,(s,url) in enumerate([('Glorot y Bengio (2010). Inicialización Xavier. PMLR 9, 249–256.','https://proceedings.mlr.press/v9/glorot10a.html'),('Kingma y Ba (2015). Adam. ICLR, arXiv 1412.6980.','https://arxiv.org/abs/1412.6980'),('Li et al. (2018). Dimensión intrínseca y subespacios. ICLR, arXiv 1804.08838.','https://arxiv.org/abs/1804.08838')]):
    txt(40,734+13*k,s,8.7,'A',blue)
    pdf.linkURL(url,(40,820-737-13*k,420,820-725-13*k),relative=0)
pdf.showPage()
pdf.save()

