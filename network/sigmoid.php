<?php

require_once "./network/number.php";

function sigmoid(array $x){
    for($i = 0; $i < count($x); $i++){
        $x[$i] = $x[$i]->sigmoid();
    }

    return $x;
}