import numpy as np
import matplotlib.pyplot as plt

class GradientDescentRegression:
    def __init__(self, learning_rate=0.01, iterations=1000):
        self.learning_rate = learning_rate
        self.iterations = iterations
        self.m = 0
        self.b = 0
        self.cost_history = []
    
    def fit(self, X, y):
        n = len(X)
        
        for _ in range(self.iterations):
            y_pred = self.m * X + self.b
            
            dm = (-2/n) * np.sum(X * (y - y_pred))
            db = (-2/n) * np.sum(y - y_pred)
            
            self.m -= self.learning_rate * dm
            self.b -= self.learning_rate * db
            
            cost = np.sum((y - y_pred) ** 2) / n
            self.cost_history.append(cost)
    
    def predict(self, X):
        return self.m * X + self.b

np.random.seed(42)
X = np.random.rand(100) * 10
y = 2.5 * X + 1 + np.random.randn(100) * 2

model = GradientDescentRegression(learning_rate=0.01, iterations=1000)
model.fit(X, y)

y_pred = model.predict(X)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].scatter(X, y, alpha=0.6, label='Data points')
axes[0].plot(X, y_pred, color='red', linewidth=2, label='Regression line')
axes[0].set_xlabel('X')
axes[0].set_ylabel('y')
axes[0].set_title('Linear Regression using Gradient Descent')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].plot(model.cost_history)
axes[1].set_xlabel('Iterations')
axes[1].set_ylabel('Cost')
axes[1].set_title('Cost Function Over Iterations')
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

print(f"Slope (m): {model.m:.4f}")
print(f"Intercept (b): {model.b:.4f}")