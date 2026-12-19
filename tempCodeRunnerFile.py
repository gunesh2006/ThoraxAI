model = load_gradcam_model("models/thorax_densenet121.keras")


for i, layer in enumerate(model.layers):
    print(i, layer.name, type(layer).__name__)

    if isinstance(layer, tf.keras.Model):
        print("Nested model:", layer.name)

        for j, sublayer in enumerate(layer.layers):
            if isinstance(sublayer, tf.keras.layers.Conv2D):
                print("   ", j, sublayer.name)