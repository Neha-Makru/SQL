CREATE DATABASE IF NOT EXISTS online_store;
USE online_store;

CREATE TABLE products (
    product_id INT PRIMARY KEY,
    product_name VARCHAR(255) NOT NULL,
    category VARCHAR(50),
    price DECIMAL(10, 2) NOT NULL
);

CREATE TABLE orders (
    order_id INT PRIMARY KEY,
    product_id INT,
    customer_id INT,
    quantity INT,
    order_date DATE,
    FOREIGN KEY (product_id) REFERENCES products(product_id)
);

INSERT INTO products (product_id, product_name, category, price) VALUES
(1, 'Laptop', 'Electronics', 1200.00),
(2, 'Mouse', 'Electronics', 25.50),
(3, 'Keyboard', 'Electronics', 75.00),
(4, 'T-shirt', 'Apparel', 20.00),
(5, 'Jeans', 'Apparel', 55.00),
(6, 'Coffee Mug', 'Home Goods', 15.00);

INSERT INTO orders (order_id, product_id, customer_id, quantity, order_date) VALUES
(101, 1, 1, 1, '2023-01-15'),
(102, 2, 2, 2, '2023-01-16'),
(103, 4, 3, 3, '2023-01-16'),
(104, 1, 1, 1, '2023-01-17'),
(105, 5, 4, 1, '2023-01-17'),
(106, 3, 2, 1, '2023-01-18'),
(107, 4, 5, 2, '2023-01-18');

SELECT
    p.product_name,
    SUM(p.price * o.quantity) AS total_revenue
FROM products p
JOIN orders o ON p.product_id = o.product_id
GROUP BY p.product_name
ORDER BY total_revenue DESC;

SELECT
    customer_id,
    COUNT(order_id) AS total_orders
FROM orders
GROUP BY customer_id
ORDER BY total_orders DESC;

SELECT
    p.category,
    SUM(o.quantity) AS total_quantity_sold
FROM products p
JOIN orders o ON p.product_id = o.product_id
GROUP BY p.category
ORDER BY total_quantity_sold DESC
LIMIT 1;
