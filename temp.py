
import tensorflow as tf

def inspect_conv_layers(model, model_name):

    print(f"\n========== {model_name} ==========")

    def inspect_layers(layers, parent=""):
        for layer in layers:

            if isinstance(layer, tf.keras.layers.Conv2D):
                print(
                    "Layer:", parent + layer.name,
                    "| Output:", layer.output.shape
                )

            # Inspect nested models
            if isinstance(layer, tf.keras.Model):
                inspect_layers(
                    layer.layers,
                    parent + layer.name + "/"
                )

    inspect_layers(model.layers)


custom_model = tf.keras.models.load_model(
    "models/thorax_scratch.keras"
)

dense_model = tf.keras.models.load_model(
    "models/thorax_densenet121.keras"
)

inspect_conv_layers(custom_model, "CUSTOM CNN")
inspect_conv_layers(dense_model, "DENSENET121")
