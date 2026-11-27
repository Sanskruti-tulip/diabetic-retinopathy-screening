
import numpy as np
import tensorflow as tf


def generate_gradcam(model, image):

    efficientnet = model.get_layer("efficientnetb0")

    avg_pool = model.get_layer("global_average_pooling2d_2")
    max_pool = model.get_layer("global_max_pooling2d")

    dense1 = model.get_layer("dense_4")
    dense2 = model.get_layer("dense_5")

    add_layer = model.get_layer("add")
    sigmoid_layer = model.get_layer("activation")
    channel_multiply = model.get_layer("multiply")

    spatial_avg = model.get_layer("lambda")
    spatial_max = model.get_layer("lambda_1")
    concat = model.get_layer("concatenate")
    spatial_conv = model.get_layer("conv2d_3")
    spatial_multiply = model.get_layer("multiply_1")

    gap = model.get_layer("global_average_pooling2d_3")
    dropout1 = model.get_layer("dropout_3")
    dense_head = model.get_layer("dense_6")
    dropout2 = model.get_layer("dropout_4")
    classifier = model.get_layer("dense_7")

    image_tensor = tf.convert_to_tensor(
        np.expand_dims(image, axis=0),
        dtype=tf.float32
    )

    with tf.GradientTape() as tape:

        features = efficientnet(
            image_tensor, training=False
        )

        tape.watch(features)

        avg = avg_pool(features)
        avg = dense1(avg)
        avg = dense2(avg)

        maximum = max_pool(features)
        maximum = dense1(maximum)
        maximum = dense2(maximum)

        attention = add_layer([avg, maximum])
        attention = sigmoid_layer(attention)

        x = channel_multiply([features, attention])

        spatial_average = spatial_avg(x)
        spatial_maximum = spatial_max(x)

        spatial = concat([
            spatial_average,
            spatial_maximum
        ])

        spatial = spatial_conv(spatial)
        x = spatial_multiply([x, spatial])

        x = gap(x)
        x = dropout1(x, training=False)
        x = dense_head(x)
        x = dropout2(x, training=False)

        predictions = classifier(x)

        predicted_class = tf.argmax(predictions[0])
        class_score = predictions[:, predicted_class]

    gradients = tape.gradient(class_score, features)

    weights = tf.reduce_mean(
        gradients,
        axis=(0, 1, 2)
    )

    feature_maps = features[0]

    heatmap = tf.reduce_sum(
        feature_maps * weights,
        axis=-1
    )

    heatmap = tf.maximum(heatmap, 0)

    heatmap = heatmap / (
        tf.reduce_max(heatmap) +
        tf.keras.backend.epsilon()
    )

    return (
        heatmap.numpy(),
        int(predicted_class),
        predictions.numpy()[0]
    )
