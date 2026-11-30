<?php
require_once "./network/number.php";

function relu(array $x){
    for($i = 0; $i < count($x); $i++){
        $x[$i] = $x[$i]->relu();
    }

    return $x;
}