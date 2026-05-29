import pina, inspect

# 1. Где живёт взвешивание и как называется
import pina.loss
print("loss module:", [x for x in dir(pina.loss) if not x.startswith("_")])

# на случай если weighting в отдельном месте:
try:
    import pina.loss.weighting as w
    print("weighting module:", [x for x in dir(w) if not x.startswith("_")])
except Exception as e:
    print("no pina.loss.weighting:", e)

# 2. Сигнатуры найденных классов взвешивания (подставь реальные имена)
from pina.loss import NeuralTangentKernelWeighting   # поправь, если иначе
print("NTK init:", inspect.signature(NeuralTangentKernelWeighting.__init__))

# 3. Как солвер принимает weighting
from pina.solver import PINN
print("PINN init:", inspect.signature(PINN.__init__))