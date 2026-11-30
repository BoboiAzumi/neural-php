<?php
require_once "./network/number.php";

class Layer {
    private int $input_shape;
    private int $output_shape;
    private array $w;
    private array $b;

    public function __construct(int $input_shape, int $output_shape){
        $this->input_shape = $input_shape;
        $this->output_shape = $output_shape;

        for($i = 0; $i < $input_shape; $i++) {
            for($j = 0; $j < $output_shape; $j++) {
                $this->w[$i][$j] = new Number(rand(0, 100) / 100);
            }
        }

        for($i = 0; $i < $output_shape; $i++) {
            $this->b[$i] = new Number(rand(0, 100) / 100);
        }
    }

    public function forward(array $x): array {
        if(count($x) != $this->input_shape){
            throw new Exception("Error");
        }

        $result = [];

        for($i = 0; $i < $this->output_shape; $i++){
            $temp = new Number(0);
            for($j = 0; $j < $this->input_shape; $j++){
                $temp = $temp->add($x[$j]->mul($this->w[$j][$i]));
            }
            $result[$i] = $temp;
        }

        for($i = 0; $i < $this->output_shape; $i++){
            $result[$i] = $result[$i]->add($this->b[$i]);
        }

        return $result;
    }

    public function update(float $learning_rate) {
        for($i = 0; $i < $this->input_shape; $i++) {
            for($j = 0; $j < $this->output_shape; $j++) {
                $this->w[$i][$j]->value -= $learning_rate * $this->w[$i][$j]->grad;
            }
        }

        for($i = 0; $i < $this->output_shape; $i++) {
            $this->b[$i]->value -= $learning_rate * $this->b[$i]->grad;
        }
    }
}