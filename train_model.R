install.packages("neuralnet")
install.packages("palmerpenguins")

library(neuralnet)
library(palmerpenguins)

# Cargar datos
data <- na.omit(penguins)

# Convertir especie a numérico
data$species <- as.numeric(factor(data$species))

# Normalización
normalize <- function(x) {
  (x - min(x)) / (max(x) - min(x))
}

features <- c("bill_length_mm","bill_depth_mm","flipper_length_mm","body_mass_g")

data_norm <- as.data.frame(lapply(data[, features], normalize))
data_norm$species <- data$species

# Entrenar modelo
set.seed(123)
model <- neuralnet(
  species ~ bill_length_mm + bill_depth_mm + flipper_length_mm + body_mass_g,
  data = data_norm,
  hidden = 3,
  linear.output = FALSE
)

# Extraer pesos
weights <- model$weights

# Guardar pesos
dput(weights, file = "weights.txt")

# Guardar también min y max para usar en Python
mins <- sapply(data[, features], min)
maxs <- sapply(data[, features], max)

write.csv(mins, "mins.csv", row.names = FALSE)
write.csv(maxs, "maxs.csv", row.names = FALSE)

print("Modelo entrenado y pesos exportados")