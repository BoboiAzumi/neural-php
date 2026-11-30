<?php
require_once "./network/number.php";

function binary_crossentropy(
    Number $y,
    Number $p,
){
    $one = new Number(1.0);

    return $y->mul($p->log())->add(
        $one->sub($y)
            ->mul($one->sub($p)->log())
    )->neg();
}