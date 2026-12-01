<?php
require_once "./network/layer.php";
require_once "./network/binary_crossentropy.php";
require_once "./network/relu.php";
require_once "./network/sigmoid.php";

$layer1 = new Layer(2, 8);
$layer2 = new Layer(8, 1);

$x = [
    [new Number(0.0), new Number(0.0)],
    [new Number(1.0), new Number(0.0)],
    [new Number(0.0), new Number(1.0)],
    [new Number(1.0), new Number(1.0)],
];

$y = [
    [new Number(0.0)],
    [new Number(1.0)],
    [new Number(1.0)],
    [new Number(0.0)],
];

$epochs = 1000;
$learning_rate = 0.1;

echo "============ TRAINING ============\n";

for($epoch = 1; $epoch <= $epochs; $epoch++){
    $loss = 0.0;
    for($step = 0; $step < count($x); $step++){
        $hidden_out = $layer1->forward($x[$step]);
        $hidden_out = relu($hidden_out);
        $z_out = $layer2->forward($hidden_out);
        $predict = sigmoid($z_out);

        $loss_func = binary_crossentropy($y[$step], $predict);

        $loss += $loss_func->value;

        $loss_func->backward();
        $layer1->update($learning_rate);
        $layer2->update($learning_rate);

        $loss_func->zero();
    }

    $loss = $loss / count($x);

    if($epoch % 200 == 0 || $epoch == 1){
        echo "[Epochs $epoch/$epochs] Loss: $loss\n";
    }
}

echo "============ TEST ============\n";
for($step = 0; $step < count($x); $step++){
    $hidden_out = $layer1->forward($x[$step]);
    $hidden_out = relu($hidden_out);
    $z_out = $layer2->forward($hidden_out);
    $predict = sigmoid($z_out);

    echo "[". $x[$step][0]->value . ", ";
    echo $x[$step][1]->value . "] ";
    echo "Actual: " . $y[$step][0]->value . " | ";
    echo "Predict: " . $predict[0]->value . "\n";
    
    $predict[0]->zero();
}