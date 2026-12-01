<?php
require_once "./network/number.php";

function binary_crossentropy(
    array $y,
    array $p,
){
    $one = new Number(1.0);
    $sum = new Number(0.0);

    for($i = 0; $i < count($y); $i++){
        $L = $y[$i]->mul(
                $p[$i]->log()
            )->add(
                $one
                    ->sub($y[$i])
                    ->mul(
                        $one->sub($p[$i])->log()
                    )
            )->neg();
        $sum = $sum->add($L);
    }

    return $sum->div(new Number(count($y)));
}