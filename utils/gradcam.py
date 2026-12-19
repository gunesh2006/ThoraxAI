
import tensorflow as tf
import numpy as np
import cv2


def generate_gradcam(
    model,
    image,
    class_index,
    layer_name,
    nested_model_name=None
):

    # Ensure Sequential model is called
    model(image, training=False)

    if nested_model_name is None:

        # Custom CNN
        target_layer = model.get_layer(layer_name)

        grad_model = tf.keras.Model(
            inputs=model.inputs,
            outputs=[
                target_layer.output,
                model.outputs[0]
            ]
        )

        with tf.GradientTape() as tape:

            conv_outputs, predictions = grad_model(
                image,
                training=False
            )

            class_score = predictions[:, class_index]

    else:

        # DenseNet121 nested model
        base_model = model.get_layer(nested_model_name)

        target_layer = base_model.get_layer(layer_name)

        nested_grad_model = tf.keras.Model(
            inputs=base_model.inputs,
            outputs=[
                target_layer.output,
                base_model.outputs[0]
            ]
        )

        base_index = model.layers.index(base_model)

        with tf.GradientTape() as tape:

            conv_outputs, base_output = nested_grad_model(
                image,
                training=False
            )

            # Pass through remaining classification layers
            x = base_output

            for layer in model.layers[base_index + 1:]:

                x = layer(x, training=False)

            predictions = x

            class_score = predictions[:, class_index]

    # Calculate gradients
    gradients = tape.gradient(
        class_score,
        conv_outputs
    )

    if gradients is None:
        raise ValueError("Gradients could not be calculated.")

    # Calculate channel weights
    weights = tf.reduce_mean(
        gradients,
        axis=(1, 2)
    )

    # Generate heatmap
    heatmap = tf.reduce_sum(
        conv_outputs[0] * weights[0],
        axis=-1
    )

    heatmap = tf.maximum(heatmap, 0)

    heatmap /= tf.reduce_max(heatmap) + 1e-8

    heatmap = heatmap.numpy()

    return create_overlay(image, heatmap)


def create_overlay(image, heatmap):

    heatmap = cv2.resize(
        heatmap,
        (image.shape[2], image.shape[1])
    )

    heatmap = np.uint8(255 * heatmap)

    heatmap = cv2.applyColorMap(
        heatmap,
        cv2.COLORMAP_JET
    )

    heatmap = cv2.cvtColor(
        heatmap,
        cv2.COLOR_BGR2RGB
    )

    original = np.uint8(
        np.clip(image[0].numpy(), 0, 1) * 255
    )

    overlay = cv2.addWeighted(
        original,
        0.6,
        heatmap,
        0.4,
        0
    )

    return overlay
