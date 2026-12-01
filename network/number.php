<?php

class Number{
    public array $prev = [];
    public Closure $__backward;
    public Closure $__zero;
    public float $grad = 0.0;
    public float $value;
    private float $__epsilon;

    public function __construct(float $value){
        $this->value = $value;
        $this->__backward = function(){};
        $this->__zero = function(){};
        $this->__epsilon = 0.000000000001;
    }

    public function add(Number $rightNumber): Number{
        $out = new Number($this->value + $rightNumber->value);

        $out->prev = [$this, $rightNumber];

        $out->__backward = function() use ($out, $rightNumber) {
            $this->grad += $out->grad;
            $rightNumber->grad += $out->grad;
        };

        return $out;
    }

    public function sub(Number $rightNumber): Number{
        $out = new Number($this->value - $rightNumber->value);

        $out->prev = [$this, $rightNumber];

        $out->__backward = function() use ($out, $rightNumber) {
            $this->grad += $out->grad;
            $rightNumber->grad -= $out->grad;
        };

        return $out;
    }

    public function mul(Number $rightNumber): Number{
        $out = new Number($this->value * $rightNumber->value);

        $out->prev = [$this, $rightNumber];

        $out->__backward = function() use ($out, $rightNumber) {
            $this->grad += $out->grad * $rightNumber->value;
            $rightNumber->grad += $out->grad * $this->value;
        };

        return $out;
    }

    public function div(Number $rightNumber): Number{
        $out = new Number($this->value / $rightNumber->value);

        $out->prev = [$this, $rightNumber];

        $out->__backward = function() use ($out, $rightNumber) {
            $this->grad += $out->grad * (1 / $rightNumber->value);
            $rightNumber->grad += $out->grad * -($this->value / ($rightNumber->value * $rightNumber->value));
        };

        return $out;
    }

    public function log(){
        $out = new Number(log($this->value));

        $out->prev = [$this];

        $out->__backward = function() use ($out){
            $this->grad += $out->grad * (1 / ($this->value + $this->__epsilon));
        };

        return $out;
    }

    public function sigmoid() {
        if($this->value >= 0){
            $value = 1 / (1 + exp(-$this->value));
        } else {
            $exp = exp($this->value);
            $value = $exp / (1 + $exp);
        }

        $out = new Number($value);
        $out->prev = [$this];

        $out->__backward = function() use ($out) {
            $this->grad += $out->grad * $out->value * (1 - $out->value);
        };

        return $out;
    }

    public function relu(): Number{
        $isPositive = $this->value > 0;
        $out = new Number($isPositive ? $this->value : 0.0);

        $out->prev = [$this];

        $out->__backward = function() use ($out, $isPositive) {
            if($isPositive){
                $this->grad += $out->grad;
            }
        };

        return $out;
    }

    public function neg() {
        $out = new Number(-$this->value);
    
        $out->prev = [$this];
    
        $out->__backward = function() use ($out) {
            $this->grad -= $out->grad;
        };
    
        return $out;
    }

    private function __recursive(Number $value, array &$visited) {
        if(in_array($value, $visited, true)){
            return;
        }

        if(count($value->prev) > 0){
            for($i = 0; $i < count($value->prev); $i++){
                $this->__recursive($value->prev[$i], $visited);
            }
        }
        
        array_push($visited, $value);

        return;
    }

    public function backward(){
        $this->grad = 1.0;
        $visited = [];

        $this->__recursive($this, $visited);

        $visited = array_reverse($visited);
        
        for($i = 0; $i < count($visited); $i++){
            ($visited[$i]->__backward)();
        }

        $this->__zero = function() use ($visited) {
            for($i = 0; $i < count($visited); $i++){
                $visited[$i]->grad = 0.0;
            }
        };
    }

    public function zero(){
        ($this->__zero)();
    }
}